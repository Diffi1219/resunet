reprocessed


predict

# 从试验目录读取配置，并自动选择最佳 checkpoint
python predict.py --work-dir work_dir/pvseg_run01

# 用 latest 断点权重推理
python predict.py --work-dir work_dir/pvseg_run01 --checkpoint-type latest

# 显式指定权重和输入输出目录
python predict.py \
  --work-dir work_dir/pvseg_run01 \
  --model-path work_dir/pvseg_run01/weights/pvseg_best_epoch_0001_step_00000110.pth \
  --input-dir data/dataset/val/image \
  --output-dir data/predictions_val

# 强制通道顺序
python predict.py --channel-order rgb
python predict.py --channel-order bgr



###############################################

evaluate

# 默认评估：pred_dir=data/predictions, true_dir=配置里的 data.val_mask
python evaluate.py

# 显式指定目录
python evaluate.py \
  --pred-dir data/predictions_val \
  --true-dir data/dataset/val/label

# 空真值样本也纳入统计
python evaluate.py --empty-policy include

# 如果你的预测后缀不是 _pred.tif
python evaluate.py --pred-suffix _mask.tif
