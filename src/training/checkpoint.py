import os
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional, Tuple
from zipfile import is_zipfile

import torch


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _numbered_checkpoint_path(save_dir, save_prefix, epoch, global_step, *, best=False):
    label = f"{save_prefix}_best" if best else save_prefix
    step = "unknown" if global_step is None else f"{global_step:08d}"
    return os.path.join(save_dir, f"{label}_epoch_{epoch + 1:04d}_step_{step}.pth")


def _numbered_checkpoints(save_dir, save_prefix, *, best=False):
    if not os.path.isdir(save_dir):
        return []
    label = f"{save_prefix}_best" if best else save_prefix
    pattern = re.compile(rf"{re.escape(label)}_epoch_(\d+)_step_(\d+|unknown)\.pth")
    checkpoints = []
    with os.scandir(save_dir) as entries:
        for entry in entries:
            match = pattern.fullmatch(entry.name)
            if match and entry.is_file():
                epoch, step = match.groups()
                checkpoints.append((int(epoch), -1 if step == "unknown" else int(step), entry.path))
    return [path for _, _, path in sorted(checkpoints)]


def latest_checkpoint_path(save_dir: str, save_prefix: str) -> str:
    paths = _numbered_checkpoints(save_dir, save_prefix)
    return paths[-1] if paths else os.path.join(save_dir, f"{save_prefix}_latest.pth")


def best_checkpoint_path(save_dir: str, save_prefix: str) -> str:
    paths = _numbered_checkpoints(save_dir, save_prefix, best=True)
    return paths[-1] if paths else os.path.join(save_dir, f"{save_prefix}_best.pth")


def migrate_legacy_checkpoints(save_dir: str, save_prefix: str) -> None:
    for role in ("best", "latest", "previous"):
        path = os.path.join(save_dir, f"{save_prefix}_{role}.pth")
        if not os.path.isfile(path):
            continue
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
        if not isinstance(payload, dict) or "epoch" not in payload:
            continue
        numbered = _numbered_checkpoint_path(
            save_dir, save_prefix, payload["epoch"], payload.get("global_step"), best=role == "best"
        )
        del payload  # Release the mapping before renaming on Windows.
        if os.path.isfile(numbered):
            os.remove(path)
        else:
            os.rename(path, numbered)


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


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
    global_step: Optional[int] = None,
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
        "global_step": global_step,
    }

    latest_path = _numbered_checkpoint_path(save_dir, save_prefix, epoch, global_step)
    best_path = _numbered_checkpoint_path(save_dir, save_prefix, epoch, global_step, best=True) if is_best else None
    with TemporaryDirectory(dir=save_dir, prefix=".checkpoint-") as staging_dir:
        new_latest = os.path.join(staging_dir, "latest.pth")
        new_best = os.path.join(staging_dir, "best.pth")

        # Prepare complete files before replacing any published checkpoints.
        torch.save(payload, new_latest)
        if best_path:
            _link_or_copy(new_latest, new_best)

        migrate_legacy_checkpoints(save_dir, save_prefix)
        os.replace(new_latest, latest_path)
        if best_path:
            os.replace(new_best, best_path)
            for path in _numbered_checkpoints(save_dir, save_prefix, best=True):
                if path != best_path:
                    os.remove(path)

    recent = _numbered_checkpoints(save_dir, save_prefix)
    for path in recent[:-2]:
        os.remove(path)

    return recent[-1], best_path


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

    latest = latest_checkpoint_path(save_dir, save_prefix)
    if os.path.isfile(latest):
        return latest
    previous = os.path.join(save_dir, f"{save_prefix}_previous.pth")
    return previous if os.path.isfile(previous) else None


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
