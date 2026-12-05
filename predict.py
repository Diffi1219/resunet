import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Dict

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from osgeo import gdal

from src.config_io import load_yaml_config
from src.experiment import config_path_for, configure_test_work_dir, experiment_logger, select_work_dir
from src.mask_metrics import MaskEvaluator, read_single_band
from src.training.checkpoint import best_checkpoint_path, latest_checkpoint_path, resolve_resume_path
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


def to_display_rgb(image_hwc: np.ndarray) -> np.ndarray:
    image = np.asarray(image_hwc)
    if image.ndim == 2:
        image = image[..., np.newaxis]
    if image.ndim != 3:
        raise ValueError(f"Unsupported display image shape: {image.shape}")

    if image.shape[2] >= 3:
        rgb = image[..., :3]
    else:
        rgb = np.repeat(image[..., :1], 3, axis=-1)

    if np.issubdtype(image.dtype, np.integer):
        scale = float(np.iinfo(image.dtype).max)
    else:
        finite = rgb[np.isfinite(rgb)]
        maximum = float(finite.max()) if finite.size else 1.0
        scale = maximum if maximum > 1.0 else 1.0

    rgb_float = np.nan_to_num(rgb.astype(np.float32) / max(scale, 1.0))
    return np.clip(rgb_float * 255.0, 0, 255).astype(np.uint8)


def make_prediction_review(image_hwc: np.ndarray, pred_mask: np.ndarray, true_mask=None) -> np.ndarray:
    original = to_display_rgb(image_hwc)
    overlay = original.copy()
    overlay[pred_mask > 0] = (0, 255, 0)

    if true_mask is not None and np.asarray(true_mask).shape == pred_mask.shape:
        ground_truth = ((np.asarray(true_mask) > 0).astype(np.uint8) * 255)
        ground_truth = np.repeat(ground_truth[..., np.newaxis], 3, axis=-1)
    else:
        ground_truth = np.zeros_like(original)

    panels = (original, ground_truth, overlay)
    titles = ("Original", "Ground Truth", "Prediction overlay")
    height, width = original.shape[:2]
    header = 28
    canvas = np.full((height + header, width * len(panels), 3), 30, dtype=np.uint8)
    for column, (title, panel) in enumerate(zip(titles, panels)):
        left = column * width
        canvas[header:height + header, left:left + width] = panel
        cv2.putText(
            canvas,
            title,
            (left + 8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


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
        latest = resolve_resume_path(
            resume_path=None, auto_resume=True, save_dir=save_dir, save_prefix=save_prefix
        )
        return latest or latest_checkpoint_path(save_dir, save_prefix)
    return best_checkpoint_path(save_dir, save_prefix)


def load_model_state(model: torch.nn.Module, model_path: str, device: torch.device) -> Dict:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    payload = torch.load(model_path, map_location=device)

    info = {"from_checkpoint": False, "epoch": None, "global_step": None}
    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"])
        info["from_checkpoint"] = True
        info["epoch"] = payload.get("epoch")
        info["global_step"] = payload.get("global_step")
    else:
        model.load_state_dict(payload)

    return info


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PV segmentation inference")
    parser.add_argument("--config", type=str, help="Training YAML config")
    parser.add_argument("--work-dir", type=str, help="Training directory containing config.yaml and weights")
    parser.add_argument("--model-path", type=str, default=None, help="Path to model/checkpoint file")
    parser.add_argument(
        "--checkpoint-type",
        choices=["best", "latest"],
        default=None,
        help="When --model-path is omitted, pick which checkpoint to load",
    )

    parser.add_argument("--input-dir", type=str, default=None, help="Input tif directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Explicitly export GeoTIFF masks to this directory")
    parser.add_argument("--true-dir", type=str, help="Ground-truth directory for test metrics")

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
    config_path = config_path_for(args.config, args.work_dir)
    train_cfg = load_yaml_config(config_path)
    train_dir = select_work_dir(train_cfg, config_path, args.work_dir)
    test_dir = configure_test_work_dir(train_cfg, train_dir)
    with experiment_logger(test_dir, "predict") as logger:
        logger.info("Configuration: %s", config_path)
        run_prediction(args, train_cfg, logger, separate_test_dir=test_dir != train_dir)


def run_prediction(args, train_cfg, logger, *, separate_test_dir=False) -> None:
    from torch.utils.tensorboard import SummaryWriter

    model_cfg = train_cfg.get("model", {}) #模型参数
    data_cfg = train_cfg.get("data", {}) #数据参数
    runtime_cfg = train_cfg.get("runtime", {}) #运行时参数
    predict_cfg = train_cfg.get("predict", {}) #推理参数
    eval_cfg = train_cfg.get("evaluate", {})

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
    output_dir = args.output_dir
    if output_dir is None and predict_cfg.get("save_masks", False):
        output_dir = predict_cfg.get("output_dir", "data/predictions")
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    tensorboard_max_images = int(predict_cfg.get("tensorboard_max_images", 20))
    if tensorboard_max_images < 0:
        raise ValueError("predict.tensorboard_max_images must be zero or greater")

    true_dir = args.true_dir
    if true_dir is None and args.input_dir is None:
        true_dir = eval_cfg.get("true_dir")
    evaluator = None
    if true_dir:
        if not os.path.isdir(true_dir):
            raise FileNotFoundError(f"Ground-truth directory not found: {true_dir}")
        evaluator = MaskEvaluator(true_dir, eval_cfg.get("empty_policy", "skip"), eval_cfg.get("verbose", False), logger)
    true_suffix = eval_cfg.get("true_suffix", ".tif")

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

    logger.info("Test model: %s, in_channels: %d, out_channels: %d, device: %s",
                model_name, in_channels, out_channels, device)
    logger.info("Checkpoint: %s, input: %s, threshold: %.4f", model_path, input_dir, threshold)
    if output_dir:
        logger.info("GeoTIFF export directory: %s", output_dir)
    if evaluator is not None:
        logger.info("Ground-truth labels: %s", true_dir)
    logger.info("Channel order: configured=%s, detected=%s, applied=%s", channel_order_cfg, detected, applied_order)

    model = build_model(model_name, in_channels=in_channels, out_channels=out_channels, pretrained=False)
    info = load_model_state(model, model_path, device)
    model.to(device)
    model.eval()

    if info["from_checkpoint"]:
        logger.info("Loaded checkpoint, epoch index: %s, training step: %s", info["epoch"], info["global_step"])
    else:
        logger.info("Loaded model state dict")

    transform = get_test_transform(in_channels)
    test_images = list_test_images(input_dir)
    logger.info("Test images: %d", len(test_images))
    if not test_images:
        return

    tb_dir = train_cfg.get("tensorboard", {}).get("log_dir", "runs")
    if not separate_test_dir:
        tb_dir = os.path.join(tb_dir, "test")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_dir = os.path.join(tb_dir, f"{Path(model_path).stem}_{timestamp}")
    logger.info("TensorBoard log directory: %s", log_dir)
    with SummaryWriter(log_dir=log_dir) as writer, torch.no_grad():
        for idx, img_name in enumerate(test_images, start=1):
            img_path = os.path.join(input_dir, img_name)
            result = read_image_with_geo(img_path)
            if result is None:
                logger.warning("Could not read image: %s", img_path)
                continue

            image_chw, proj, geotransform = result
            image_hwc = apply_channel_policy(image_chw, applied_order, in_channels)

            tensor_img = transform(image=image_hwc)["image"].unsqueeze(0).to(device)
            logits = model(tensor_img)
            pred_mask = (logits[0, 0].sigmoid() > threshold).cpu().numpy().astype(np.uint8) * 255
            if not no_morphology:
                pred_mask = apply_morphology(pred_mask, kernel_size=max(1, morph_kernel))

            stem = Path(img_name).stem
            if idx <= tensorboard_max_images:
                true_mask = None
                if true_dir:
                    true_path = os.path.join(true_dir, f"{stem}{true_suffix}")
                    if os.path.isfile(true_path):
                        true_mask = read_single_band(true_path)
                review = make_prediction_review(image_hwc, pred_mask, true_mask)
                writer.add_image("test/predictions", review, idx, dataformats="HWC")
            if evaluator is not None:
                evaluator.update(pred_mask, f"{stem}{true_suffix}")
            if output_dir:
                save_mask_as_tif(os.path.join(output_dir, f"{stem}_pred.tif"), pred_mask, proj, geotransform)
            logger.info("Iter(test) [%d/%d]  image: %s", idx, len(test_images), img_name)

        if evaluator is not None:
            for name, score in evaluator.summarize(len(test_images)).items():
                writer.add_scalar(f"test/{name}", score, info["global_step"] or 0)


if __name__ == "__main__":
    predict()
