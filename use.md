# Windows 上使用 ResNet50-UNet 分割光伏板

## 1. 创建环境与安装依赖

### 1.1 进入项目目录并激活环境

在 Windows 的 Anaconda Prompt 中逐条执行。后续项目命令都从这个目录运行。

```bat
cd /d "C:\ZZworkspace\zyworkspace\project\codes\dis\resunet"
conda env list
```

如果列表中已有 `resune`，直接激活。

```bat
conda activate resune
```

首次使用且 `resune` 尚未创建时，按 [environment.yml](environment.yml) 安装 Python 3.10、GDAL、Albumentations、TensorBoard 等依赖。[GDAL 安装文档](https://gdal.org/en/stable/download.html)

```bat
conda env create --file environment.yml
conda activate resune
```

已有环境需要补装依赖时，在项目目录执行 `conda env update --name resune --file environment.yml`。

### 1.2 安装 PyTorch 和 TorchVision

环境已经装好 PyTorch 时，可直接执行本节末尾的版本检查。首次安装且 NVIDIA 驱动支持 CUDA 12.6 时，选择 CUDA 版。

```bat
pip install "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu126
```

仅用 CPU 时，选择 CPU 版，并将配置里的 `runtime.device` 设为 `cpu`。[PyTorch 官方安装命令](https://pytorch.org/get-started/previous-versions/)

```bat
pip install "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cpu
```

检查 Python 和已安装的软件包版本。CUDA 12.6 版的 PyTorch 版本会显示 `+cu126`。

```bat
python --version
pip show torch torchvision
```

## 2. 下载 ResNet50 编码器权重

仓库使用 TorchVision 的 ImageNet-1K V2 预训练权重初始化编码器。光伏板分割需要通过本项目训练生成完整的 ResNet50-UNet checkpoint，也可以用已有的同架构光伏分割 checkpoint 直接推理。[ResNet50 官方权重说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)

用浏览器下载 [resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth)，保存到 `C:\ZZworkspace\zyworkspace\project\weights\cv\resnet`。如果已下载，直接检查配置中的 `model.encoder_weights` 是否指向该文件。

SHA-256 应为 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`。

## 3. 配置数据与训练参数

编辑 [configs/train_default.yaml](configs/train_default.yaml)。三个数据集已指向 `C:\ZZworkspace\zyworkspace\project\datasets\dis\General` 下的 `train`、`val`、`test`，每个目录都有 `image` 和 `label`，文件按同名 GeoTIFF 配对。可直接使用现有切片。

| 配置项 | 用途 |
| --- | --- |
| `model.encoder_weights` | 全新训练时读取的 ResNet50 编码器权重路径 |
| `data.train_img`、`data.train_mask`、`data.val_img`、`data.val_mask` | 训练和验证的影像及标签目录 |
| `data.test_img`、`evaluate.true_dir` | 测试影像和真实标签目录 |
| `train.epochs`、`train.batch_size`、`optimizer.lr` | 默认 50 轮、每批 2 张、初始学习率 `0.0001`。显存不足时将 `train.batch_size` 改为 `1` |
| `scheduler.name`、`scheduler.min_lr` | 当前主配置使用 `cosine`，也可选 `constant` 或 `log`。衰减策略默认最低学习率 `0.000001` |
| `runtime.device`、`train.num_workers` | 默认单卡 CUDA，Windows 的 DataLoader 默认用 `0` 个子进程 |
| `work_dir_root`、`checkpoint.save_prefix` | 试验默认建在仓库的 `work_dir/` 下，权重文件名前缀为 `pvseg` |
| `validation.threshold`、`predict.threshold` | 验证和推理的二值化阈值，默认都为 `0.5` |
| `tensorboard.log_every`、`visualization.fixed_samples` | 默认每 50 次更新写训练日志，每轮按配置中的顺序显示指定的四张验证影像 |

### 选择学习率策略

在 YAML 中调整 `scheduler.name`，也可以用 `--scheduler` 和 `--min-lr` 覆盖。

| 策略 | 曲线 |
| --- | --- |
| `constant` | 全程使用 `optimizer.lr` |
| `cosine` | 从 `optimizer.lr` 按半个余弦周期平滑降至 `scheduler.min_lr` |
| `log` | 前期下降较快，后期逐渐放缓，最终达到 `scheduler.min_lr`。`scheduler.log_strength` 控制前期下降幅度，默认 `9.0` |


```bat
python train.py --config configs/train_default.yaml 
```

学习率按优化器更新次数计算。日志中的 `train/lr` 对应该步实际使用的学习率。续训沿用已保存的调度计划，延长训练时，超出原计划的更新使用最低学习率。改用另一种策略或调整其参数时，从下一次更新起按新配置和剩余更新数计算。

## 4. 训练、试验归档与 TensorBoard

在已激活 `resune` 的 Anaconda Prompt 中运行。

```bat
python train.py --config configs/pvseg_resnet50.yaml --work-dir work_dir/pvseg_resnet50/train
```

省略 `--work-dir` 时，会用配置文件名和时间戳自动创建试验子目录。每次训练启动后将实际使用的配置（包括命令行覆盖项）保存为 `config.yaml`，并在终端与 `train.log` 同步输出时间、epoch、迭代步、学习率和 loss。[MMEngine 日志格式](https://mmengine.readthedocs.io/en/latest/advanced_tutorials/logging.html)

每轮验证后在试验的 `weights/` 目录更新 checkpoint，保留一个最佳文件和最近两轮的文件。

| 文件名示例 | 保存规则 |
| --- | --- |
| `pvseg_best_epoch_0001_step_00000110.pth` | 验证 loss 创新低时替换最佳文件，供默认推理使用 |
| `pvseg_epoch_0002_step_00000220.pth` | 最近一轮，自动续训从这里加载 |
| `pvseg_epoch_0001_step_00000110.pth` | 上一轮，每次保存后自动清理更早的轮次 |

文件名中的 `epoch` 从 1 开始，`step` 是保存时已完成的累计优化器更新次数。旧 checkpoint 若没有记录更新步数，转换后的文件名会显示 `step_unknown`。

```text
work_dir/pvseg_run01/
├── config.yaml
├── train.log
├── predict.log
├── weights/
└── vis_data/
    ├── scalars.json
    ├── tensorboard/
    └── vis_image/pvseg/
```

如果要续训，指定原试验目录即可加载其中的配置和 `latest`。`--epochs` 表示训练的总轮数。

```bat
python train.py --work-dir work_dir/pvseg_resnet50 --epochs 80
```

另开一个 Anaconda Prompt，激活 `resune` 后启动 TensorBoard。

```bat
conda activate resune
cd /d "C:\ZZworkspace\zyworkspace\project\codes\dis\resunet"
tensorboard --logdir work_dir --host 127.0.0.1 --port 6006 --samples_per_plugin=images=5000
```

保持这个终端运行，在浏览器打开 [TensorBoard](http://127.0.0.1:6006)。

- **Scalars** 中的 `train/loss` 和 `train/lr` 每 50 次优化器更新记录一次。每轮验证记录 `val/precision`、`val/recall`、`val/f1`、`val/iou`、验证 loss 和像素 Accuracy，验证指标的 Step 使用 epoch 编号。验证指标由整套验证集的像素计数汇总。
- **Images** 中的 `val/fixed_samples` 每个 epoch 写入一次，Step 滑块显示验证的轮次 `1、2、3…`。四张固定图各占一行，依次为原图、GT、预测掩码和叠加图。绿色表示仅 GT、红色表示仅预测、黄色表示两者重合。对应 PNG 位于 `vis_data/vis_image/pvseg/pred_epoch_<轮数>.png`。
- `vis_data/scalars.json` 中，验证记录的 `step` 表示轮次，`global_step` 记录累计优化器更新数。续训会追加文本和标量日志，TensorBoard 在 `vis_data/tensorboard/` 下生成新的事件子目录，轮数和更新步数从 checkpoint 接续。

`--samples_per_plugin=images=5000` 可让 TensorBoard 保留当前测试集全部 4802 个预测步数。[TensorBoard 采样说明](https://github.com/tensorflow/tensorboard#is-my-data-being-downsampled-am-i-really-seeing-all-the-data)

## 5. 测试集推理与评估

训练结束后，使用同一个试验目录运行测试。

```bat
python predict.py --work-dir work_dir/pvseg_run01
```

测试默认加载该试验 `weights/` 下的最佳 checkpoint，使用配置中的测试标签在内存里计算逐图平均的 IoU、F1、Precision 和 Recall。指标写入 `predict.log` 和 TensorBoard 的 `test/mean_*`，默认跳过无光伏标注的图块。使用 `--input-dir` 指定其他影像时，可加 `--true-dir` 指向对应标签。

在 **Images** 中选择 `test/predictions` 查看二值预测掩码。图片的 Step 是按文件名排序后的测试影像序号，可在 `predict.log` 中查到对应文件名。默认只写 TensorBoard 事件。需要单独导出 GeoTIFF 时，可显式传入 `--output-dir`。

已有光伏分割 checkpoint 时，在推理命令后加 `--model-path "C:\路径\分割模型.pth"`，或在 YAML 中设定 `predict.model_path`。使用最新 checkpoint 时可加 `--checkpoint-type latest`，并保持 `predict.model_path` 为 `null`。
