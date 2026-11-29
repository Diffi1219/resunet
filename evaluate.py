import argparse
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config_io import load_yaml_config
from src.experiment import config_path_for, configure_test_work_dir, experiment_logger, select_work_dir
from src.mask_metrics import MaskEvaluator, read_single_band


def collect_pred_files(pred_dir: str, suffix: str) -> List[str]:
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
    return [f for f in sorted(os.listdir(pred_dir)) if f.endswith(suffix)]


def resolve_true_name(pred_name: str, pred_suffix: str, true_suffix: str) -> str:
    stem = pred_name[: -len(pred_suffix)] if pred_name.endswith(pred_suffix) else pred_name
    return f"{stem}{true_suffix}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate prediction masks")
    parser.add_argument("--config", type=str, help="Training YAML config")
    parser.add_argument("--work-dir", type=str, help="Training directory containing config.yaml")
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
    config_path = config_path_for(args.config, args.work_dir)
    train_cfg = load_yaml_config(config_path)
    train_dir = select_work_dir(train_cfg, config_path, args.work_dir)
    test_dir = configure_test_work_dir(train_cfg, train_dir)
    with experiment_logger(test_dir, "evaluate") as logger:
        logger.info("Configuration: %s", config_path)
        run_evaluation(args, train_cfg, logger)


def run_evaluation(args, train_cfg, logger) -> None:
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
        logger.warning("No %s files found in %s", pred_suffix, pred_dir)
        return

    evaluator = MaskEvaluator(true_dir, empty_policy, verbose, logger)
    sample_data = []

    logger.info("Evaluation inputs: predictions=%s, labels=%s, files=%d", pred_dir, true_dir, len(pred_files))

    for pred_name in pred_files:
        true_name = resolve_true_name(pred_name, pred_suffix, true_suffix)
        pred_path = os.path.join(pred_dir, pred_name)
        pred_array = read_single_band(pred_path)
        true_array = evaluator.update(pred_array, true_name)
        if true_array is not None and len(sample_data) < 6:
            sample_data.append((true_array, pred_array, (pred_array > 0).astype(np.uint8)))

    mean_metrics = evaluator.summarize(len(pred_files))
    if mean_metrics and not args.no_viz:
        viz_dir = resolve_viz_dir(train_cfg)
        os.makedirs(viz_dir, exist_ok=True)
        metrics_path = os.path.join(viz_dir, "eval_metrics.png")
        save_metrics_chart(mean_metrics, metrics_path)
        logger.info("Metrics chart: %s", metrics_path)

        samples_path = os.path.join(viz_dir, "eval_samples.png")
        save_sample_grid(sample_data, samples_path)
        logger.info("Sample comparison: %s", samples_path)


if __name__ == "__main__":
    evaluate_predictions()
