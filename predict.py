import argparse
import os
from typing import Dict, Optional

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from osgeo import gdal

from src.config_io import load_yaml_config
from src.training.factories import build_model
from src.training.rgb_check import inspect_training_channel_order, resolve_channel_order


def get_test_transform(n_channels: int) -> A.Compose:
    n_channels = int(n_channels)
    if n_channels == 3:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        # For multi-band data, default to simple 0-1 scaling.
        mean = [0.0] * n_channels
        std = [1.0] * n_channels

    return A.Compose(
        [
            A.Normalize(
                mean=mean,
                std=std,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )


def apply_morphology(mask_np: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask_np, cv2.MORPH_CLOSE, kernel)


def list_test_images(image_dir: str):
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Input image directory not found: {image_dir}")
    return [f for f in sorted(os.listdir(image_dir)) if f.lower().endswith((".tif", ".tiff"))]


def read_image_with_geo(img_path: str):
    ds = gdal.Open(img_path)
    if ds is None:
        return None

    arr = ds.ReadAsArray()
    proj = ds.GetProjection()
    geotransform = ds.GetGeoTransform()
    ds = None

    if arr is None:
        return None
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape} ({img_path})")

    return arr, proj, geotransform


def apply_channel_policy(chw: np.ndarray, channel_order: str, in_channels: int) -> np.ndarray:
    if chw.shape[0] < in_channels:
        raise ValueError(f"Image channels({chw.shape[0]}) < required in_channels({in_channels})")

    chw = chw[:in_channels, :, :]
    hwc = np.transpose(chw, (1, 2, 0))

    # Only reverse when explicit BGR policy and first 3 channels are used as RGB semantics.
    if in_channels >= 3 and channel_order.lower() == "bgr":
        hwc[:, :, :3] = hwc[:, :, :3][:, :, ::-1]

    return hwc


def save_mask_as_tif(save_path: str, mask: np.ndarray, projection: str, geotransform) -> None:
    driver = gdal.GetDriverByName("GTiff")
    out_ds = driver.Create(save_path, mask.shape[1], mask.shape[0], 1, gdal.GDT_Byte)
    out_ds.SetProjection(projection)
    out_ds.SetGeoTransform(geotransform)
    out_band = out_ds.GetRasterBand(1)
    out_band.WriteArray(mask)
    out_band.FlushCache()
    out_ds = None


def choose_model_weights_path(args, train_cfg: Dict) -> str:
    if args.model_path:
        return args.model_path

    ckpt_cfg = train_cfg.get("checkpoint", {})
    save_dir = ckpt_cfg.get("save_dir", "weights")
    save_prefix = ckpt_cfg.get("save_prefix", "pvseg")
    mode = args.checkpoint_type.lower()

    if mode == "latest":
        return os.path.join(save_dir, f"{save_prefix}_latest.pth")
    return os.path.join(save_dir, f"{save_prefix}_best.pth")


def load_model_state(model: torch.nn.Module, model_path: str, device: torch.device) -> Dict:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    payload = torch.load(model_path, map_location=device)

    info = {"from_checkpoint": False, "epoch": None}
    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"])
        info["from_checkpoint"] = True
        info["epoch"] = payload.get("epoch")
    else:
        model.load_state_dict(payload)

    return info


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PV segmentation inference")
    parser.add_argument("--config", type=str, default="configs/train_default.yaml", help="Training YAML config")
    parser.add_argument("--model-path", type=str, default=None, help="Path to model/checkpoint file")
    parser.add_argument(
        "--checkpoint-type",
        choices=["best", "latest"],
        default=None,
        help="When --model-path is omitted, pick which checkpoint to load",
    )

    parser.add_argument("--input-dir", type=str, default=None, help="Input tif directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Output prediction directory")

    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--in-channels", type=int, default=None, help="Input channels override")
    parser.add_argument("--out-channels", type=int, default=None, help="Output channels override")

    parser.add_argument("--device", type=str, default=None, help="Runtime device override")
    parser.add_argument("--threshold", type=float, default=None, help="Binary threshold for sigmoid prob")
    parser.add_argument("--channel-order", choices=["auto", "rgb", "bgr"], default=None, help="Input channel order policy")

    parser.add_argument("--no-morphology", action="store_true", default=None, help="Disable morphology post-process")
    parser.add_argument("--morph-kernel", type=int, default=None, help="Morphology kernel size")
    return parser


def predict() -> None:
    args = build_arg_parser().parse_args()
    train_cfg = load_yaml_config(args.config)

    model_cfg = train_cfg.get("model", {}) #模型参数
    data_cfg = train_cfg.get("data", {}) #数据参数
    runtime_cfg = train_cfg.get("runtime", {}) #运行时参数
    predict_cfg = train_cfg.get("predict", {}) #推理参数

    model_name = args.model or model_cfg.get("name", "ResNet34UNet")
    in_channels = int(args.in_channels or model_cfg.get("in_channels", 3))
    out_channels = int(args.out_channels or model_cfg.get("out_channels", 1))

    runtime_device = args.device or runtime_cfg.get("device", "cuda")
    if runtime_device.startswith("cuda") and not torch.cuda.is_available():
        runtime_device = "cpu"
    device = torch.device(runtime_device)

    if args.model_path is None and predict_cfg.get("model_path"):
        args.model_path = predict_cfg.get("model_path")
    if args.checkpoint_type is None:
        args.checkpoint_type = str(predict_cfg.get("checkpoint_type", "best"))

    model_path = choose_model_weights_path(args, train_cfg)
    input_dir = args.input_dir or predict_cfg.get("input_dir") or data_cfg.get("test_img", "data/dataset/test/image")
    output_dir = args.output_dir or predict_cfg.get("output_dir", "data/predictions")
    os.makedirs(output_dir, exist_ok=True)

    threshold = args.threshold if args.threshold is not None else float(predict_cfg.get("threshold", 0.5))
    no_morphology = args.no_morphology
    if no_morphology is None:
        no_morphology = bool(predict_cfg.get("no_morphology", False))
    morph_kernel = args.morph_kernel if args.morph_kernel is not None else int(predict_cfg.get("morph_kernel", 5))

    # Resolve channel order using train config + actual sample metadata.
    channel_order_cfg = args.channel_order or data_cfg.get("channel_order", "auto")
    report = inspect_training_channel_order(input_dir)
    detected = report.get("detected_order") if report.get("status") == "ok" else None
    applied_order = resolve_channel_order(channel_order_cfg, detected)

    print(f"[推理配置] model={model_name} | in={in_channels} out={out_channels} | device={device}")
    print(f"[推理配置] model_path={model_path} | input={input_dir} | output={output_dir}")
    print(f"[通道策略] configured={channel_order_cfg} | detected={detected} | applied={applied_order}")

    model = build_model(model_name, in_channels=in_channels, out_channels=out_channels)
    info = load_model_state(model, model_path, device)
    model.to(device)
    model.eval()

    if info["from_checkpoint"]:
        print(f"[权重加载] checkpoint 模式 | epoch={info['epoch']}")
    else:
        print("[权重加载] raw state_dict 模式")

    transform = get_test_transform(in_channels)
    test_images = list_test_images(input_dir)
    print(f"[开始推理] total_images={len(test_images)}")

    with torch.no_grad():
        for idx, img_name in enumerate(test_images, start=1):
            img_path = os.path.join(input_dir, img_name)
            result = read_image_with_geo(img_path)
            if result is None:
                print(f"[跳过] 无法读取影像: {img_path}")
                continue

            image_chw, proj, geotransform = result
            image_hwc = apply_channel_policy(image_chw, applied_order, in_channels)

            tensor_img = transform(image=image_hwc)["image"].unsqueeze(0).to(device)
            logits = model(tensor_img)
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).float()

            pred_mask = preds.squeeze().cpu().numpy()
            pred_mask = (pred_mask * 255).astype(np.uint8)
            if not no_morphology:
                pred_mask = apply_morphology(pred_mask, kernel_size=max(1, morph_kernel))

            save_path = os.path.join(output_dir, img_name.replace(".tif", "_pred.tif").replace(".tiff", "_pred.tif"))
            save_mask_as_tif(save_path, pred_mask, proj, geotransform)
            print(f"[{idx}/{len(test_images)}] ✅ {save_path}")


if __name__ == "__main__":
    predict()
