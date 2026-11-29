#!/usr/bin/env python3
"""遍历不同二值化阈值，找到最优 IoU。"""
from osgeo import gdal
import numpy as np, os, sys

pred_dir = sys.argv[1] if len(sys.argv) > 1 else \
    '/home/diffi/workspace/BiRefNet/e_preds/pv_experimen--epoch_200-reso_512x512/pv_test'
gt_dir = sys.argv[2] if len(sys.argv) > 2 else \
    '/home/diffi/workspace/BiRefNet/datasets/dis/General/pv_test/gt'

best_iou, best_t = 0, 0
for t in range(1, 11):
    tp = fp = fn = 0
    for f in os.listdir(pred_dir):
        pred = gdal.Open(os.path.join(pred_dir, f)).ReadAsArray()
        gt = gdal.Open(os.path.join(gt_dir, f)).ReadAsArray()
        pred_bin = pred >= t
        gt_bin = gt > 0
        tp += (pred_bin & gt_bin).sum()
        fp += (pred_bin & ~gt_bin).sum()
        fn += (~pred_bin & gt_bin).sum()
    iou = tp / (tp + fp + fn + 1e-6)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    print(f'Threshold={t:2d}: IoU={iou:.4f}, F1={f1:.4f}, Precision={prec:.4f}, Recall={rec:.4f}')
    if iou > best_iou:
        best_iou, best_t = iou, t

print(f'\nBest threshold: {best_t}, IoU: {best_iou:.4f}')
