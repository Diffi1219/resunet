import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist

from src.training.checkpoint import unwrap_model


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, dist_enabled, threshold):
    model.eval()
    model = unwrap_model(model)
    if dist_enabled:
        # Validation shards can have different lengths. Synchronize batch-norm buffers once.
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)

    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    counts = torch.zeros(4, dtype=torch.int64, device=device)
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        outputs = model(images)
        loss_sum += criterion(outputs, masks)

        pred = outputs.sigmoid() > threshold
        target = masks > 0
        counts[0] += (pred & target).sum()
        counts[1] += (pred & ~target).sum()
        counts[2] += (~pred & target).sum()
        counts[3] += target.numel()

    loss_stats = torch.stack((loss_sum, loss_sum.new_tensor(len(loader))))
    if dist_enabled:
        dist.all_reduce(loss_stats)
        dist.all_reduce(counts)

    loss_sum, batches = loss_stats.tolist()
    tp, fp, fn, pixels = counts.tolist()
    return {
        "loss": loss_sum / batches,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "iou": tp / max(1, tp + fp + fn),
        "accuracy": (pixels - fp - fn) / pixels,
    }


def resolve_fixed_samples(dataset, sample_stems):
    indices = {Path(name).stem: index for index, name in enumerate(dataset.images)}
    selected = []
    for stem in sample_stems:
        if stem not in indices:
            raise FileNotFoundError(f"Fixed validation image {stem!r} not found in {dataset.image_dir}")
        index = indices[stem]
        mask_path = Path(dataset.mask_dir) / dataset.images[index]
        if not mask_path.is_file():
            raise FileNotFoundError(f"Fixed validation mask not found: {mask_path}")
        selected.append(index)
    return selected


@torch.no_grad()
def save_pred_samples(model, dataset, indices, device, threshold, epoch, save_path, *, writer, global_step):
    model = unwrap_model(model)
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 3.2 * len(indices)), squeeze=False)
    for row, index in zip(axes, indices):
        image, mask = dataset.read_pair(index)
        image_tensor = dataset.transform(image=image)["image"].unsqueeze(0).to(device)
        pred = (model(image_tensor)[0, 0].sigmoid() > threshold).cpu().numpy()
        target = mask > 0

        if image.shape[2] >= 3:
            rgb = image[..., :3].astype(np.float32) / 255.0
        else:
            rgb = np.repeat(image[..., :1], 3, axis=-1).astype(np.float32) / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
        overlay = rgb.copy()
        foreground = target | pred
        colors = np.stack((pred, target, np.zeros_like(target)), axis=-1)
        overlay[foreground] = 0.45 * rgb[foreground] + 0.55 * colors[foreground]

        row[0].imshow(rgb)
        row[0].set_title(f"Image\n{Path(dataset.images[index]).stem}", fontsize=8)
        row[1].imshow(target, cmap="gray", vmin=0, vmax=1)
        row[1].set_title("Ground Truth")
        row[2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        row[2].set_title("Prediction")
        row[3].imshow(overlay)
        row[3].set_title("Overlay (GT / Pred / Both)")
        for axis in row:
            axis.axis("off")

    fig.suptitle(f"Epoch {epoch} | {global_step} Optimizer Updates | Validation Samples")
    fig.tight_layout()
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        if writer is not None:
            writer.add_figure("val/fixed_samples", fig, epoch, close=False)
    finally:
        plt.close(fig)
