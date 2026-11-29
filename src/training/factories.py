import torch
import torch.nn as nn
from torch.optim import AdamW, SGD, Optimizer

from src.model.ResNet34UNet import ResNet34UNet
from src.model.ResNet50UNet import ResNet50UNet
from src.model.ResNet101UNet import ResNet101UNet
from src.model.UNet import UNet


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(pred)
        iflat = prob.reshape(-1)
        tflat = target.reshape(-1)
        intersection = (iflat * tflat).sum()
        dice = (2.0 * intersection + self.smooth) / (iflat.sum() + tflat.sum() + self.smooth)
        return 1.0 - dice


class MixedLoss(nn.Module):
    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.bce(pred, target) + (1.0 - self.alpha) * self.dice(pred, target)


def build_model(name: str, in_channels: int, out_channels: int, *, pretrained=True, encoder_weights=None) -> nn.Module:
    key = name.lower()
    if key in {"resnet50unet", "resnet50_unet"}:
        return ResNet50UNet(in_channels, out_channels, pretrained=pretrained, encoder_weights=encoder_weights)
    if pretrained and encoder_weights:
        raise ValueError("model.encoder_weights is only supported by ResNet50UNet")
    if key == "unet":
        return UNet(in_channels=in_channels, out_channels=out_channels)
    if key in {"resnet34unet", "resnet34_unet"}:
        return ResNet34UNet(in_channels, out_channels, pretrained=pretrained)
    if key in {"resnet101unet", "resnet101_unet"}:
        return ResNet101UNet(in_channels, out_channels, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {name}")


def build_loss(name: str, alpha: float = 0.5) -> nn.Module:
    key = name.lower()
    if key in {"mixedloss", "mixed", "bce_dice"}:
        return MixedLoss(alpha=alpha)
    if key in {"bce", "bcewithlogits", "bcewithlogitsloss"}:
        return nn.BCEWithLogitsLoss()
    if key in {"dice", "diceloss"}:
        return DiceLoss()
    raise ValueError(f"Unknown loss name: {name}")


def build_optimizer(name: str, params, lr: float, weight_decay: float = 0.0, momentum: float = 0.9) -> Optimizer:
    key = name.lower()
    if key == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer name: {name}")
