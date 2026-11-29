import json
import os
import random
from contextlib import ExitStack
from datetime import datetime
from time import perf_counter
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.dataset import PVSegDataset, get_transforms
from src.experiment import config_path_for, configure_work_dir, experiment_logger, save_config, select_work_dir
from src.training.checkpoint import (
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
)
from src.training.config import build_arg_parser, load_config
from src.training.distributed import cleanup_distributed, init_distributed, is_main_process
from src.training.factories import build_loss, build_model, build_optimizer
from src.training.lr_schedule import UpdateLRSchedule, build_lr_schedule
from src.training.rgb_check import inspect_training_channel_order, resolve_channel_order
from src.training.validation import resolve_fixed_samples, save_pred_samples, validate_one_epoch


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


def maybe_report_channel_order(config: Dict, logger) -> str:
    report = inspect_training_channel_order(config["data"]["train_img"])
    configured = config["data"].get("channel_order", "auto")

    if report.get("status") == "ok":
        detected = report.get("detected_order")
        resolved = resolve_channel_order(configured, detected)
        if logger is not None:
            logger.info(
                "RGB "
                f"sample={report.get('image_path')} | "
                f"bands={report.get('raster_count')} | "
                f"interp={report.get('color_interpretations')} | "
                f"detected={detected} | "
                f"applied={resolved}"
            )
        return resolved

    if logger is not None:
        logger.warning("RGB %s", report.get("message", "unknown error"))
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
    if not len(train_ds) or not len(val_ds):
        raise ValueError("Training and validation directories must each contain GeoTIFF images")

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
        val_sampler = range(dist_info["rank"], len(val_ds), dist_info["world_size"])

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
    dist_enabled: bool,
    global_step: int,
    log_every: int,
    lr_schedule: UpdateLRSchedule,
    logger=None,
    writer=None,
    scalar_log=None,
) -> float:
    model.train()
    running = 0.0

    started = perf_counter()
    for iteration, (images, masks) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        step = global_step + iteration
        lr = lr_schedule.lr_at(step - 1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()

        batch_loss = loss.item()
        running += batch_loss
        if logger is not None and (step % log_every == 0 or iteration == len(loader)):
            seconds = (perf_counter() - started) / iteration
            logger.info("Epoch(train) [%d][%d/%d]  step: %d  lr: %.4e  time: %.4f  loss: %.4f",
                        epoch + 1, iteration, len(loader), step, lr, seconds, batch_loss)
            if step % log_every == 0:
                if writer is not None:
                    writer.add_scalar("train/loss", batch_loss, step)
                    writer.add_scalar("train/lr", lr, step)
                if scalar_log is not None:
                    print(json.dumps({"mode": "train", "epoch": epoch + 1, "iter": iteration,
                                      "step": step, "lr": lr, "time": seconds, "loss": batch_loss}), file=scalar_log)

    return reduce_loss_stats(running, len(loader), device, dist_enabled)


def setup_model_optimizer(config: Dict, device: torch.device, dist_info: Dict, pretrained: bool):
    model = build_model(
        config["model"]["name"],
        int(config["model"]["in_channels"]),
        int(config["model"]["out_channels"]),
        pretrained=pretrained,
        encoder_weights=config["model"].get("encoder_weights"),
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


def run_training(config: Dict, dist_info: Dict, resources: ExitStack, logger=None, scalar_log=None) -> None:
    main_process = logger is not None
    device = pick_device(config, dist_info)

    seed = int(config["train"].get("seed", 42)) + int(dist_info.get("rank", 0))
    set_seed(seed)

    channel_order = maybe_report_channel_order(config, logger)

    train_loader, val_loader, train_sampler = build_dataloaders(config, dist_info, channel_order)
    val_threshold = float(config.get("validation", {}).get("threshold", 0.5))
    if not 0.0 <= val_threshold <= 1.0:
        raise ValueError("validation.threshold must be between 0 and 1")

    viz_cfg = config.get("visualization", {})
    save_visuals = main_process and not viz_cfg.get("disabled", False)
    viz_dir = _resolve_viz_dir(config) if save_visuals else ""
    fixed_indices = resolve_fixed_samples(val_loader.dataset, viz_cfg.get("fixed_samples", [])) if save_visuals else []

    save_dir = config["checkpoint"]["save_dir"]
    save_prefix = config["checkpoint"]["save_prefix"]
    auto_resume = bool(config["checkpoint"].get("auto_resume", True))
    resume_path = resolve_resume_path(
        resume_path=config.get("resume"),
        auto_resume=auto_resume,
        save_dir=save_dir,
        save_prefix=save_prefix,
    )
    model, optimizer, criterion = setup_model_optimizer(config, device, dist_info, pretrained=not resume_path)
    criterion = criterion.to(device)

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")
    train_losses: List[float] = []
    val_losses: List[float] = []
    saved_schedule = None
    if resume_path:
        ckpt = load_checkpoint(resume_path, model, optimizer=optimizer, scheduler=None, map_location="cpu")
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        saved_step = ckpt.get("global_step")
        global_step = int(saved_step) if saved_step is not None else start_epoch * len(train_loader)
        best_loss = float(ckpt.get("best_val_loss", float("inf")))
        train_losses = ckpt.get("train_losses") or []
        val_losses = ckpt.get("val_losses") or []
        saved_schedule = ckpt.get("scheduler_state_dict")
        if main_process:
            logger.info("Resume from %s. Completed epochs: %d, updates: %d", resume_path, start_epoch, global_step)

    epochs = int(config["train"]["epochs"])
    lr_schedule = build_lr_schedule(config, (epochs - start_epoch) * len(train_loader), global_step, saved_schedule)
    if main_process:
        logger.info(
            f"model={config['model']['name']} | "
            f"loss={config['loss']['name']} | "
            f"optimizer={config['optimizer']['name']} | "
            f"device={device} | "
            f"ddp={dist_info['enabled']} | "
            f"world_size={dist_info['world_size']}"
        )
        logger.info("Training samples: %d, validation samples: %d, batches per epoch: %d",
                    len(train_loader.dataset), len(val_loader.dataset), len(train_loader))
        logger.info("LR schedule: %s, base_lr: %.4e, min_lr: %.4e, start_step: %d, planned_updates: %d",
                    lr_schedule.name, lr_schedule.base_lr, lr_schedule.min_lr,
                    lr_schedule.start_step + 1, lr_schedule.total_steps)

    tb_cfg = config.get("tensorboard", {})
    log_every = int(tb_cfg.get("log_every", 50))
    if log_every < 1:
        raise ValueError("tensorboard.log_every must be positive")
    writer = None
    if main_process and tb_cfg.get("enabled", False) and start_epoch < epochs:
        from torch.utils.tensorboard import SummaryWriter

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        log_dir = os.path.join(tb_cfg.get("log_dir", "runs"), save_prefix, timestamp)
        writer = resources.enter_context(SummaryWriter(log_dir=log_dir))
        logger.info("TensorBoard log directory: %s", log_dir)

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
            dist_info["enabled"],
            global_step,
            log_every,
            lr_schedule,
            logger,
            writer,
            scalar_log,
        )
        global_step += len(train_loader)
        val_metrics = validate_one_epoch(model, val_loader, criterion, device, dist_info["enabled"], val_threshold)
        avg_val_loss = val_metrics["loss"]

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
                scheduler=lr_schedule,
                best_val_loss=best_loss,
                latest_val_loss=avg_val_loss,
                config=config,
                is_best=is_best,
                train_losses=train_losses,
                val_losses=val_losses,
                global_step=global_step,
            )
            logger.info("Epoch(val) [%d][%d/%d]  train_loss: %.4f  %s", epoch + 1,
                        len(val_loader), len(val_loader), avg_train_loss,
                        "  ".join(f"{name}: {value:.4f}" for name, value in val_metrics.items()))
            logger.info("Latest checkpoint: %s", latest_path)
            if best_path:
                logger.info("Best checkpoint: %s", best_path)

            if scalar_log is not None:
                print(json.dumps({"mode": "val", "epoch": epoch + 1, "step": epoch + 1, "global_step": global_step,
                                  "train_loss": avg_train_loss, **val_metrics}), file=scalar_log)

            if writer is not None:
                writer.add_scalar("epoch/train_loss", avg_train_loss, epoch + 1)
                for name, value in val_metrics.items():
                    writer.add_scalar(f"val/{name}", value, epoch + 1)

            if save_visuals:
                os.makedirs(viz_dir, exist_ok=True)
                save_loss_curve(train_losses, val_losses, os.path.join(viz_dir, "loss_curve.png"))
                indices = fixed_indices or range(min(3, len(val_loader.dataset)))
                save_pred_samples(
                    model,
                    val_loader.dataset,
                    indices,
                    device,
                    val_threshold,
                    epoch + 1,
                    os.path.join(viz_dir, f"pred_epoch_{epoch + 1}.png"),
                    writer=writer,
                    global_step=global_step,
                )

            if writer is not None:
                writer.flush()

        if dist_info["enabled"]:
            dist.barrier()


def train() -> None:
    args = build_arg_parser().parse_args()
    args.config = config_path_for(args.config, args.work_dir)
    config = load_config(args)
    dist_info = init_distributed(config)
    with ExitStack() as resources:
        resources.callback(cleanup_distributed, dist_info)
        main_process = is_main_process(dist_info)
        work_dir = select_work_dir(config, args.config, args.work_dir, training=True) if main_process else None
        if dist_info["enabled"]:
            paths = [work_dir]
            dist.broadcast_object_list(paths, src=0)
            work_dir = paths[0]
        configure_work_dir(config, work_dir)

        logger = resources.enter_context(experiment_logger(work_dir, "train")) if main_process else None
        scalar_log = None
        if main_process and work_dir is not None:
            logger.info("Work directory: %s", work_dir)
            logger.info("Saved configuration: %s", save_config(config, work_dir))
            scalar_path = work_dir / "vis_data" / "scalars.json"
            scalar_path.parent.mkdir(exist_ok=True)
            scalar_log = resources.enter_context(scalar_path.open("a", encoding="utf-8", buffering=1))
        run_training(config, dist_info, resources, logger, scalar_log)


if __name__ == "__main__":
    train()
