import os
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from osgeo import gdal # 导入 GDAL


def probe_image_channel_order(img_path):
    """Inspect band color interpretation of a GeoTIFF and infer RGB/BGR order."""
    ds = gdal.Open(img_path)
    if ds is None:
        return {
            "status": "error",
            "message": f"Cannot open image: {img_path}",
        }

    raster_count = ds.RasterCount
    interps = []
    for idx in range(1, raster_count + 1):
        interp = ds.GetRasterBand(idx).GetColorInterpretation()
        interps.append(gdal.GetColorInterpretationName(interp))
    ds = None

    detected_order = "unknown"
    if raster_count >= 3:
        head = [item.lower() for item in interps[:3]]
        if head == ["red", "green", "blue"]:
            detected_order = "rgb"
        elif head == ["blue", "green", "red"]:
            detected_order = "bgr"

    return {
        "status": "ok",
        "image_path": img_path,
        "raster_count": raster_count,
        "color_interpretations": interps,
        "detected_order": detected_order,
    }

class PVSegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, channel_order="rgb", in_channels=3):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.channel_order = channel_order
        self.in_channels = int(in_channels)
        self.images = sorted(name for name in os.listdir(image_dir) if name.lower().endswith((".tif", ".tiff")))

    def __len__(self):
        return len(self.images)

    def read_pair(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index])

        # ==========================================
        # 1. 使用 GDAL 读取图像
        # ==========================================
        img_ds = gdal.Open(img_path)
        if img_ds is None:
            raise FileNotFoundError(f"无法打开影像: {img_path}")

        # ReadAsArray 返回形状: (Channels, Height, Width)
        image = img_ds.ReadAsArray()
        img_ds = None

        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)
        if image.ndim != 3:
            raise ValueError(f"不支持的影像维度: {image.shape} ({img_path})")

        if image.shape[0] < self.in_channels:
            raise ValueError(
                f"影像通道数不足{self.in_channels}: {image.shape[0]} ({img_path})"
            )

        # 训练使用指定通道数；若源数据通道更多，仅取前 N 通道。
        image = image[: self.in_channels, :, :]
        
        # Albumentations 需要 (H, W, C) 格式
        # np.transpose 把维度从 (0, 1, 2) 重新排列为 (1, 2, 0)
        image = np.transpose(image, (1, 2, 0))

        # 若数据以 BGR 读入，切换到 RGB 以匹配常见 Normalize 配置。
        if self.channel_order.lower() == "bgr" and image.shape[2] >= 3:
            if image.shape[2] == 3:
                image = image[:, :, ::-1].copy()
            else:
                first3 = image[:, :, :3][:, :, ::-1]
                rest = image[:, :, 3:]
                image = np.concatenate([first3, rest], axis=2).copy()

        # ==========================================
        # 2. 使用 GDAL 读取掩码 (Mask)
        # ==========================================
        mask_ds = gdal.Open(mask_path)
        if mask_ds is None:
            raise FileNotFoundError(f"无法打开掩码: {mask_path}")
        mask = mask_ds.ReadAsArray() # 掩码通常是单通道的 (H, W)
        mask_ds = None
        
        # BCE 需要值为 0 或 1 的 float32 标签，也兼容 0/255 掩码。
        mask = (mask > 0).astype(np.float32)
        return image, mask

    def __getitem__(self, index):
        image, mask = self.read_pair(index)
        # ==========================================
        # 3. 执行数据增强
        # ==========================================
        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        # ==========================================
        # 4. 调整掩码维度
        # ==========================================
        # 模型输出是 [1, H, W]，所以我们需要给掩码增加一个通道维度
        if isinstance(mask, torch.Tensor):
            mask = mask.unsqueeze(0) if mask.ndim == 2 else mask
        else:
            mask = np.expand_dims(mask, axis=0) if mask.ndim == 2 else mask

        return image, mask

# --- 数据增强流水线 (与之前保持一致) ---
def get_transforms(n_channels=3):
    n_channels = int(n_channels)
    if n_channels == 3:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        # For multi-band data, default to simple 0-1 scaling.
        mean = [0.0] * n_channels
        std = [1.0] * n_channels

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Normalize(
            mean=mean,
            std=std,
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Normalize(
            mean=mean,
            std=std,
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])
    
    return train_transform, val_transform
