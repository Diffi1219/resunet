reprocessed


predict

# 默认：从 configs/train_default.yaml 读取配置，
# 并自动找 weights/{save_prefix}_best.pth
python predict.py

# 用 latest 断点权重推理
python predict.py --checkpoint-type latest

# 显式指定权重和输入输出目录
python predict.py \
  --model-path weights/pvseg_best.pth \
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