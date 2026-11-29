import os
from typing import Any, Dict, Optional, Tuple

import torch


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def latest_checkpoint_path(save_dir: str, save_prefix: str) -> str:
    return os.path.join(save_dir, f"{save_prefix}_latest.pth")


def best_checkpoint_path(save_dir: str, save_prefix: str) -> str:
    return os.path.join(save_dir, f"{save_prefix}_best.pth")


def save_checkpoint(
    *,
    save_dir: str,
    save_prefix: str,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    best_val_loss: float,
    latest_val_loss: float,
    config: Dict[str, Any],
    is_best: bool,
    train_losses: Optional[list] = None,
    val_losses: Optional[list] = None,
) -> Tuple[str, Optional[str]]:
    ensure_dir(save_dir)

    payload = {
        "epoch": epoch,
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": best_val_loss,
        "latest_val_loss": latest_val_loss,
        "config": config,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }

    latest_path = latest_checkpoint_path(save_dir, save_prefix)
    torch.save(payload, latest_path)

    best_path = None
    if is_best:
        best_path = best_checkpoint_path(save_dir, save_prefix)
        torch.save(payload, best_path)

    return latest_path, best_path


def resolve_resume_path(
    *,
    resume_path: Optional[str],
    auto_resume: bool,
    save_dir: str,
    save_prefix: str,
) -> Optional[str]:
    if resume_path:
        return resume_path
    if not auto_resume:
        return None

    candidate = latest_checkpoint_path(save_dir, save_prefix)
    return candidate if os.path.isfile(candidate) else None


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location)
    unwrap_model(model).load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if ckpt.get("rng_state") is not None:
        torch.set_rng_state(ckpt["rng_state"])
    if torch.cuda.is_available() and ckpt.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])

    return ckpt
