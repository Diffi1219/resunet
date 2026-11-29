import os
import random
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.dataset import PVSegDataset, get_transforms
from src.training.checkpoint import (
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
)
from src.training.config import parse_and_load_config
from src.training.distributed import cleanup_distributed, init_distributed, is_main_process
from src.training.factories import build_loss, build_model, build_optimizer
from src.training.rgb_check import inspect_training_channel_order, resolve_channel_order


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(config: Dict, dist_info: Dict) -> torch.device:
    if dist_info["enabled"]:
        return dist_info["device"]

    runtime_device = str(config["runtime"]["device"]).lower()
    if runtime_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if runtime_device.startswith("cuda:") and torch.cuda.is_available():
        return torch.device(runtime_device)
    return torch.device("cpu")


def maybe_report_channel_order(config: Dict, main_process: bool) -> str:
    report = inspect_training_channel_order(config["data"]["train_img"])
    configured = config["data"].get("channel_order", "auto")

    if report.get("status") == "ok":
        detected = report.get("detected_order")
        resolved = resolve_channel_order(configured, detected)
        if main_process:
            print(
                "[RGB检查] "
                f"sample={report.get('image_path')} | "
                f"bands={report.get('raster_count')} | "
                f"interp={report.get('color_interpretations')} | "
                f"detected={detected} | "
                f"applied={resolved}"
            )
        return resolved

    if main_process:
        print(f"[RGB检查] {report.get('message', 'unknown error')}")
    return "rgb" if configured == "auto" else configured


def build_dataloaders(config: Dict, dist_info: Dict, channel_order: str):
    in_channels = int(config["model"].get("in_channels", 3))
    train_tf, val_tf = get_transforms(n_channels=in_channels)
    train_ds = PVSegDataset(
        config["data"]["train_img"],
        config["data"]["train_mask"],
        transform=train_tf,
        channel_order=channel_order,
        in_channels=in_channels,
    )
    val_ds = PVSegDataset(
        config["data"]["val_img"],
        config["data"]["val_mask"],
        transform=val_tf,
        channel_order=channel_order,
        in_channels=in_channels,
    )

    num_workers = int(config["train"].get("num_workers", 0))
    batch_size = int(config["train"]["batch_size"])
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_sampler = None
    val_sampler = None
    if dist_info["enabled"]:
        train_sampler = DistributedSampler(
            train_ds,
            num_replicas=dist_info["world_size"],
            rank=dist_info["rank"],
            shuffle=True,
            drop_last=False,
        )
        val_sampler = DistributedSampler(
            val_ds,
            num_replicas=dist_info["world_size"],
            rank=dist_info["rank"],
            shuffle=False,
            drop_last=False,
        )

    train_loader = DataLoader(
        train_ds,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        sampler=val_sampler,
        **loader_kwargs,
    )
    return train_loader, val_loader, train_sampler


def reduce_loss_stats(loss_sum: float, steps: int, device: torch.device, dist_enabled: bool) -> float:
    stats = torch.tensor([loss_sum, float(steps)], dtype=torch.float64, device=device)
    if dist_enabled:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    denom = max(1.0, stats[1].item())
    return stats[0].item() / denom


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    main_process: bool,
    dist_enabled: bool,
) -> float:
    model.train()
    running = 0.0

    iterator = tqdm(loader, leave=True) if main_process else loader
    for images, masks in iterator:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running += loss.item()
        if main_process:
            iterator.set_description(f"Epoch [{epoch + 1}/{total_epochs}] train")
            iterator.set_postfix(loss=loss.item())

    return reduce_loss_stats(running, len(loader), device, dist_enabled)


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    dist_enabled: bool,
) -> float:
    model.eval()
    running = 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, masks)
        running += loss.item()

    return reduce_loss_stats(running, len(loader), device, dist_enabled)


def setup_model_optimizer(config: Dict, device: torch.device, dist_info: Dict):
    model = build_model(
        config["model"]["name"],
        int(config["model"]["in_channels"]),
        int(config["model"]["out_channels"]),
    ).to(device)

    if dist_info["enabled"]:
        model = DDP(
            model,
            device_ids=[dist_info["local_rank"]],
            output_device=dist_info["local_rank"],
            find_unused_parameters=bool(config["distributed"].get("find_unused_parameters", False)),
        )

    optimizer = build_optimizer(
        config["optimizer"]["name"],
        model.parameters(),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.0)),
        momentum=float(config["optimizer"].get("momentum", 0.9)),
    )
    criterion = build_loss(
        config["loss"]["name"],
        alpha=float(config["loss"].get("alpha", 0.5)),
    )
    return model, optimizer, criterion


def _resolve_viz_dir(config: Dict) -> str:
    viz_cfg = config.get("visualization", {})
    base = viz_cfg.get("save_dir", "visuals")
    prefix = config.get("checkpoint", {}).get("save_prefix", "pvseg")
    return os.path.join(base, prefix)


def save_loss_curve(train_losses: List[float], val_losses: List[float], save_path: str) -> None:
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, "b-", label="Train Loss", linewidth=1.5)
    ax.plot(epochs, val_losses, "r-", label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_pred_samples(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
    save_path: str,
    num_samples: int = 3,
) -> None:
    model.eval()
    images, masks = next(iter(val_loader))
    num_samples = min(num_samples, images.shape[0])
    images = images[:num_samples].to(device)
    masks = masks[:num_samples].to(device)

    with torch.no_grad():
        preds = model(images)
    images = images.cpu()
    masks = masks.cpu()
    preds = preds.cpu()

    fig, axes = plt.subplots(num_samples, 3, figsize=(10, 3.5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        img = images[i]
        in_c = img.shape[0]
        if in_c >= 3:
            disp = img[:3].permute(1, 2, 0).numpy()
            disp = (disp - disp.min()) / (disp.max() - disp.min() + 1e-8)
        else:
            disp = img[0].numpy()
        axes[i, 0].imshow(disp, cmap="gray" if in_c < 3 else None)
        axes[i, 0].set_title(f"Image (bands={in_c})")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(masks[i, 0].numpy(), cmap="gray")
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

        pred_mask = (torch.sigmoid(preds[i, 0]) > 0.5).float().numpy()
        axes[i, 2].imshow(pred_mask, cmap="gray")
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")

    plt.suptitle(f"Epoch {epoch} — Validation Predictions")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train() -> None:
    config = parse_and_load_config()
    dist_info = init_distributed(config)
    main_process = is_main_process(dist_info)
    device = pick_device(config, dist_info)

    seed = int(config["train"].get("seed", 42)) + int(dist_info.get("rank", 0))
    set_seed(seed)

    channel_order = maybe_report_channel_order(config, main_process)

    train_loader, val_loader, train_sampler = build_dataloaders(config, dist_info, channel_order)
    model, optimizer, criterion = setup_model_optimizer(config, device, dist_info)
    criterion = criterion.to(device)

    save_dir = config["checkpoint"]["save_dir"]
    save_prefix = config["checkpoint"]["save_prefix"]
    auto_resume = bool(config["checkpoint"].get("auto_resume", True))
    resume_path = resolve_resume_path(
        resume_path=config.get("resume"),
        auto_resume=auto_resume,
        save_dir=save_dir,
        save_prefix=save_prefix,
    )

    start_epoch = 0
    best_loss = float("inf")
    train_losses: List[float] = []
    val_losses: List[float] = []
    if resume_path and isinstance(resume_path, str):
        ckpt = load_checkpoint(resume_path, model, optimizer=optimizer, scheduler=None, map_location="cpu")
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_loss = float(ckpt.get("best_val_loss", float("inf")))
        train_losses = ckpt.get("train_losses") or []
        val_losses = ckpt.get("val_losses") or []
        if main_process:
            print(f"[恢复训练] checkpoint={resume_path} | start_epoch={start_epoch}")

    if main_process:
        print(
            "[训练配置] "
            f"model={config['model']['name']} | "
            f"loss={config['loss']['name']} | "
            f"optimizer={config['optimizer']['name']} | "
            f"device={device} | "
            f"ddp={dist_info['enabled']} | "
            f"world_size={dist_info['world_size']}"
        )

    viz_disabled = bool(config.get("visualization", {}).get("disabled", False))
    viz_dir = _resolve_viz_dir(config) if (main_process and not viz_disabled) else ""

    epochs = int(config["train"]["epochs"])
    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        avg_train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            epochs,
            main_process,
            dist_info["enabled"],
        )
        avg_val_loss = validate_one_epoch(model, val_loader, criterion, device, dist_info["enabled"])

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        is_best = avg_val_loss < best_loss
        if is_best:
            best_loss = avg_val_loss

        if main_process:
            latest_path, best_path = save_checkpoint(
                save_dir=save_dir,
                save_prefix=save_prefix,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                best_val_loss=best_loss,
                latest_val_loss=avg_val_loss,
                config=config,
                is_best=is_best,
                train_losses=train_losses,
                val_losses=val_losses,
            )
            print(
                f"-> Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | "
                f"latest={latest_path}"
            )
            if best_path:
                print(f"[最优刷新] best checkpoint saved at: {best_path}")

            if not viz_disabled:
                os.makedirs(viz_dir, exist_ok=True)
                save_loss_curve(train_losses, val_losses,
                                os.path.join(viz_dir, "loss_curve.png"))
                if (epoch + 1) % 10 == 0:
                    save_pred_samples(
                        model.module if dist_info["enabled"] else model,
                        val_loader,
                        device,
                        epoch + 1,
                        os.path.join(viz_dir, f"pred_epoch_{epoch + 1}.png"),
                    )

        if dist_info["enabled"]:
            dist.barrier()

    cleanup_distributed(dist_info)


if __name__ == "__main__":
    train()