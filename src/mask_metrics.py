from collections import Counter
from pathlib import Path

import numpy as np
from osgeo import gdal


def read_single_band(path) -> np.ndarray:
    ds = gdal.Open(str(path))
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


def calculate_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred_bool = pred > 0
    target_bool = target > 0
    tp = (pred_bool & target_bool).sum()
    fp = (pred_bool & ~target_bool).sum()
    fn = (~pred_bool & target_bool).sum()

    iou = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
    return {"iou": float(iou), "f1": float(f1), "precision": float(precision), "recall": float(recall)}


class MaskEvaluator:
    def __init__(self, true_dir, empty_policy, verbose, logger):
        self.true_dir = Path(true_dir)
        self.empty_policy = empty_policy
        self.verbose = verbose
        self.logger = logger
        self.totals = Counter()
        self.valid_images = 0
        self.missing_true = 0
        self.shape_mismatch = 0
        self.skipped_empty = 0

    def update(self, pred, true_name):
        true_path = self.true_dir / true_name
        if not true_path.is_file():
            self.missing_true += 1
            self.logger.warning("Missing ground truth: %s", true_path)
            return None

        target = read_single_band(true_path)
        if pred.shape != target.shape:
            self.shape_mismatch += 1
            self.logger.warning("Shape mismatch: %s, prediction=%s, label=%s", true_name, pred.shape, target.shape)
            return None
        if self.empty_policy == "skip" and not np.any(target > 0):
            self.skipped_empty += 1
            return None

        metrics = calculate_metrics(pred, target)
        self.totals.update(metrics)
        self.valid_images += 1
        if self.verbose:
            self.logger.info("%s  %s", true_name, "  ".join(f"{name}: {value:.4f}" for name, value in metrics.items()))
        return target

    def summarize(self, count):
        self.logger.info("Test samples: %d, evaluated: %d, missing labels: %d, shape mismatches: %d, empty skipped: %d",
                         count, self.valid_images, self.missing_true, self.shape_mismatch, self.skipped_empty)
        if not self.valid_images:
            self.logger.warning("No valid samples for statistics")
            return {}

        means = {f"mean_{name}": total / self.valid_images for name, total in self.totals.items()}
        self.logger.info("Iter(test) [%d/%d]  %s", count, count,
                         "  ".join(f"{name}: {value:.4f}" for name, value in means.items()))
        return means
