import argparse
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from osgeo import gdal

from src.config_io import load_yaml_config


def read_single_band(path: str) -> np.ndarray:
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(f"Cannot open raster: {path}")

    arr = ds.ReadAsArray()
    ds = None

    if arr is None:
        raise ValueError(f"Raster has no array data: {path}")

    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unsupported raster shape {arr.shape}: {path}")
    return arr


def calculate_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred_bool = (pred > 0).astype(bool)
    target_bool = (target > 0).astype(bool)

    tp = np.logical_and(pred_bool, target_bool).sum()
    fp = np.logical_and(pred_bool, ~target_bool).sum()
    fn = np.logical_and(~pred_bool, target_bool).sum()

    iou = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-6)

    return {"iou": float(iou), "f1": float(f1), "precision": float(precision), "recall": float(recall)}


def collect_pred_files(pred_dir: str, suffix: str) -> List[str]:
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
    return [f for f in sorted(os.listdir(pred_dir)) if f.endswith(suffix)]


def resolve_true_name(pred_name: str, pred_suffix: str, true_suffix: str) -> str:
    stem = pred_name[: -len(pred_suffix)] if pred_name.endswith(pred_suffix) else pred_name
    return f"{stem}{true_suffix}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate prediction masks")
    parser.add_argument("--config", type=str, default="configs/train_default.yaml", help="Training YAML config")
    parser.add_argument("--pred-dir", type=str, default=None, help="Prediction directory")
    parser.add_argument("--true-dir", type=str, default=None, help="Ground-truth label directory")
    parser.add_argument("--pred-suffix", type=str, default=None, help="Prediction file suffix")
    parser.add_argument("--true-suffix", type=str, default=None, help="Ground-truth file suffix")
    parser.add_argument(
        "--empty-policy",
        choices=["skip", "include"],
        default=None,
        help="How to handle samples where ground truth has no positive pixels",
    )
    parser.add_argument("--verbose", action="store_true", default=None, help="Print per-image metrics")
    parser.add_argument("--no-viz", action="store_true", default=False, help="Disable visualization output")
    return parser


def save_metrics_chart(metrics: Dict[str, float], save_path: str) -> None:
    labels = ["IoU", "F1", "Precision", "Recall"]
    values = [metrics[f"mean_{k}"] for k in ["iou", "f1", "precision", "recall"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=["#2196F3", "#4CAF50", "#FF9800", "#E91E63"], width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.4f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Evaluation Metrics")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_sample_grid(sample_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], save_path: str) -> None:
    n = len(sample_data)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for row_idx, (true_mask, pred_mask, pred_binary) in enumerate(sample_data):
        axes[row_idx, 0].imshow(true_mask, cmap="gray")
        axes[row_idx, 0].set_title("Ground Truth")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(pred_mask, cmap="gray")
        axes[row_idx, 1].set_title("Prediction (raw)")
        axes[row_idx, 1].axis("off")

        overlay = np.zeros((*true_mask.shape, 3), dtype=np.float32)
        overlay[..., 1] = (true_mask > 0).astype(np.float32) * 0.7
        overlay[..., 2] = (pred_binary > 0).astype(np.float32) * 0.7
        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title("Overlay (green=GT, blue=pred)")
        axes[row_idx, 2].axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def resolve_viz_dir(train_cfg: Dict) -> str:
    viz_cfg = train_cfg.get("visualization", {})
    viz_dir = viz_cfg.get("save_dir", "visuals")
    prefix = train_cfg.get("checkpoint", {}).get("save_prefix", "pvseg")
    return os.path.join(viz_dir, prefix)


def evaluate_predictions() -> None:
    args = build_arg_parser().parse_args()
    train_cfg = load_yaml_config(args.config)

    eval_cfg = train_cfg.get("evaluate", {})

    pred_dir = args.pred_dir or eval_cfg.get("pred_dir", "data/predictions")
    pred_suffix = args.pred_suffix or eval_cfg.get("pred_suffix", "_pred.tif")
    true_suffix = args.true_suffix or eval_cfg.get("true_suffix", ".tif")
    empty_policy = args.empty_policy or eval_cfg.get("empty_policy", "skip")
    verbose = args.verbose if args.verbose is not None else bool(eval_cfg.get("verbose", False))

    if args.true_dir:
        true_dir = args.true_dir
    else:
        true_dir = eval_cfg.get("true_dir") or train_cfg.get("data", {}).get("val_mask", "data/dataset/val/label")

    pred_files = collect_pred_files(pred_dir, pred_suffix)
    if not pred_files:
        print(f"No {pred_suffix} files found in {pred_dir}.")
        return

    total_iou = 0.0
    total_f1 = 0.0
    total_precision = 0.0
    total_recall = 0.0
    valid_images = 0

    skipped_empty = 0
    missing_true = 0
    shape_mismatch = 0

    sample_data = []

    print(f"[evaluate] pred_dir={pred_dir} | true_dir={true_dir} | files={len(pred_files)}")

    for pred_name in pred_files:
        true_name = resolve_true_name(pred_name, pred_suffix, true_suffix)
        pred_path = os.path.join(pred_dir, pred_name)
        true_path = os.path.join(true_dir, true_name)

        if not os.path.isfile(true_path):
            missing_true += 1
            print(f"Missing ground truth, skip: {true_path}")
            continue

        pred_array = read_single_band(pred_path)
        true_array = read_single_band(true_path)

        if pred_array.shape != true_array.shape:
            shape_mismatch += 1
            print(f"Shape mismatch, skip: {pred_name} | pred={pred_array.shape} true={true_array.shape}")
            continue

        if true_array.sum() == 0 and empty_policy == "skip":
            skipped_empty += 1
            continue

        metrics = calculate_metrics(pred_array, true_array)
        total_iou += metrics["iou"]
        total_f1 += metrics["f1"]
        total_precision += metrics["precision"]
        total_recall += metrics["recall"]
        valid_images += 1

        if len(sample_data) < 6:
            sample_data.append((true_array, pred_array, (pred_array > 0).astype(np.uint8)))

        if verbose:
            print(f"{true_name}: IoU={metrics['iou']:.4f}, F1={metrics['f1']:.4f}, "
                  f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}")

    print("\n==================== evaluation summary ====================")
    print(f"input predictions: {len(pred_files)}")
    print(f"valid samples:     {valid_images}")
    print(f"missing true:      {missing_true}")
    print(f"shape mismatch:    {shape_mismatch}")
    print(f"empty skipped:     {skipped_empty}")

    if valid_images > 0:
        mean_metrics = {
            "mean_iou": total_iou / valid_images,
            "mean_f1": total_f1 / valid_images,
            "mean_precision": total_precision / valid_images,
            "mean_recall": total_recall / valid_images,
        }
        print(f"Mean IoU:       {mean_metrics['mean_iou']:.4f}")
        print(f"Mean F1:        {mean_metrics['mean_f1']:.4f}")
        print(f"Mean Precision: {mean_metrics['mean_precision']:.4f}")
        print(f"Mean Recall:    {mean_metrics['mean_recall']:.4f}")
        print("============================================================")

        if not args.no_viz:
            viz_dir = resolve_viz_dir(train_cfg)
            os.makedirs(viz_dir, exist_ok=True)

            metrics_path = os.path.join(viz_dir, "eval_metrics.png")
            save_metrics_chart(mean_metrics, metrics_path)
            print(f"[visual] metrics chart saved to: {metrics_path}")

            samples_path = os.path.join(viz_dir, "eval_samples.png")
            save_sample_grid(sample_data, samples_path)
            print(f"[visual] sample grid saved to: {samples_path}")
    else:
        print("No valid samples for statistics.")
        print("============================================================")


if __name__ == "__main__":
    evaluate_predictions()
