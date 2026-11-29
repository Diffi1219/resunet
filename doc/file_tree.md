# 项目文件树与文件作用说明

基于 PyTorch 的遥感影像光伏板语义分割项目。
流程：原始 GeoTIFF + shp 标注 → 切片预处理 → 训练 → 推理 → 评估。

## 文件树

```
rs_Project_temp/
├── train.py                  # 训练入口
├── predict.py                # 推理入口
├── evaluate.py               # 评估入口
├── find_threshold.py         # 二值化阈值搜索脚本
├── checkt.sh                 # 监控 reprocess 线程数的调试脚本
├── Dockerfile                # Docker 环境构建（miniconda + rs_env）
├── environment.yml           # conda 环境定义（rs_env）
├── environment.txt           # 当前环境的 pip freeze 导出
├── reprocess.spec            # PyInstaller 打包配置（打 reprocess.exe）
├── CLAUDE.md                 # Claude Code 项目说明（命令速查）
├── 快速理解.md               # 项目快速入门（5 步流程）
│
├── configs/
│   ├── train_default.yaml    # 默认配置（模型 ResNet50UNet / loss / optimizer / 数据路径等）
│   └── traintest.yaml        # 实验配置（ResNet101UNet）
│
├── src/                      # 核心源码包
│   ├── reprocess.py          # 切片预处理：GeoTIFF+shp → 语义分割 mask 数据集
│   ├── reprocess_coco.py     # 切片预处理：输出 COCO 实例分割格式
│   ├── dataset.py            # PyTorch Dataset（GDAL 读 GeoTIFF，albumentations 增强）
│   ├── config_io.py          # YAML 配置读取 / 深度合并工具
│   ├── model/
│   │   ├── UNet.py           # 基础 U-Net
│   │   ├── ResNet34UNet.py   # ResNet34 编码器 U-Net
│   │   ├── ResNet50UNet.py   # ResNet50 编码器 U-Net
│   │   └── ResNet101UNet.py  # ResNet101 编码器 U-Net
│   └── training/
│       ├── config.py         # 训练配置默认值与 CLI 参数解析
│       ├── factories.py      # 构建模型/优化器/loss 的工厂（含 DiceLoss 等）
│       ├── checkpoint.py     # checkpoint 保存 / 恢复工具
│       ├── distributed.py    # DDP 分布式初始化
│       └── rgb_check.py      # 影像通道顺序（RGB/BGR）检查
│
├── data/                     # 原始数据与预测输出
│   ├── E49Mosaic/            # 原始 GeoTIFF 影像及其矢量框 shp
│   ├── guangfu/              # 光伏板手工标注 shp 矢量
│   └── predictions/          # predict.py 输出的 *_pred.tif
│
├── dataset/                  # 语义分割格式数据集（reprocess.py 生成）
│   ├── train/ val/ test/     # 各含 image/ 与 label/ 目录，GeoTIFF 切片
│   └── .reprocess_manifest.json
│
├── dataset_coco/             # COCO 实例分割格式数据集（reprocess_coco.py 生成）
│   ├── annotations/          # instances_{train,val,test}.json
│   ├── images/               # train/ val/ test/ 切片图像
│   └── .reprocess_manifest.json
│
├── weights/
│   ├── pvseg_best_epoch_0001_step_00000110.pth  # 验证集最优权重
│   └── pvseg_epoch_0002_step_00000220.pth       # 最近 epoch 权重示例
│
├── visuals/                  # 各实验的可视化输出（loss 曲线、评估样例图）
│   ├── pvseg/                # 基线实验
│   ├── pvseg_brnet_原始/
│   ├── pvseg_brnet修改loss/
│   ├── pvseg_修改loss和GDT/
│   └── pvseg_resnet101unet/  # 含 pred_epoch_10~50.png
│
├── doc/                      # 项目文档
│   ├── file_tree.md          # 本文件
│   ├── TRAINING_README.md    # train.py + src/training 重构说明
│   ├── coco_format_reference.md  # COCO 官方格式要点摘要
│   ├── reprocess_coco_changes.md # COCO 格式简介及本项目改动
│   └── pe_readme.md          # 预处理/预测命令速查
│
├── build/                    # PyInstaller 构建中间产物（reprocess.exe）
└── dist/                     # PyInstaller 打包输出
    └── reprocess/
        ├── reprocess.exe     # 可直接分发的 Windows 预处理程序
        └── README.md
```

## 各文件详细说明

### 顶层脚本

| 文件 | 作用 |
|---|---|
| [train.py](../train.py) | 训练入口。读取 YAML 配置，支持 DDP 多卡训练，输出权重与 loss 曲线到 `weights/`。 |
| [predict.py](../predict.py) | 推理入口。加载权重对 GeoTIFF 切片预测，输出二值掩膜到 `data/predictions/`；推理前会检查影像通道顺序。 |
| [evaluate.py](../evaluate.py) | 评估入口。计算 IoU / F1 / Precision / Recall，输出指标图和样例可视化。 |
| [find_threshold.py](../find_threshold.py) | 遍历 0.1~1.0 的二值化阈值，找 IoU 最优阈值（针对 BiRefNet 实验输出）。 |
| [checkt.sh](../checkt.sh) | 后台运行 reprocess 并每 0.2s 打印线程数，用于调试多线程切片。 |
| [Dockerfile](../Dockerfile) | 基于 miniconda3，用 environment.yml 建 rs_env 镜像。 |
| [reprocess.spec](../reprocess.spec) | PyInstaller 配置，将 `src/reprocess.py` 打包为 Windows 可执行文件（捆绑 GDAL/PROJ 数据）。 |

### 配置

| 文件 | 作用 |
|---|---|
| [configs/train_default.yaml](../configs/train_default.yaml) | 公用配置：模型（ResNet50UNet）、loss（MixedLoss）、优化器（AdamW）、数据路径、预处理参数。 |
| [configs/traintest.yaml](../configs/traintest.yaml) | 对照实验配置：ResNet101UNet。 |
| [environment.yml](../environment.yml) | conda 环境定义（Python 3.10 + PyTorch + GDAL）。 |
| [environment.txt](../environment.txt) | rs_env 已安装包的清单导出。 |

### src/ 模块

| 文件 | 作用 |
|---|---|
| [src/reprocess.py](../src/reprocess.py) | 核心预处理（~1000 行）：大图 GeoTIFF 按 shp 范围/网格切片，光栅化标注为 mask，多线程处理，写 manifest。 |
| [src/reprocess_coco.py](../src/reprocess_coco.py) | 同上的 COCO 版本：输出图片 + instances JSON（多边形标注）。 |
| [src/dataset.py](../src/dataset.py) | PyTorch Dataset：GDAL 读 GeoTIFF，albumentations 做增强，含通道顺序探测。 |
| [src/config_io.py](../src/config_io.py) | `load_yaml_config` / `deep_update`：加载并深度合并 YAML 配置。 |
| [src/model/UNet.py](../src/model/UNet.py) | 经典 U-Net（DoubleConv 编解码结构）。 |
| [src/model/ResNet34/50/101UNet.py](../src/model/ResNet50UNet.py) | 用 torchvision ResNet 作编码器的 U-Net 变体，三个深度档位。 |
| [src/training/config.py](../src/training/config.py) | 训练默认配置字典（DEFAULT_CONFIG）与 CLI 覆盖解析。 |
| [src/training/factories.py](../src/training/factories.py) | `build_model/build_optimizer/build_loss` 工厂函数，含 DiceLoss 等实现。 |
| [src/training/checkpoint.py](../src/training/checkpoint.py) | 权重保存/加载、DDP 模型解包、目录创建。 |
| [src/training/distributed.py](../src/training/distributed.py) | DDP 初始化，读取 WORLD_SIZE 等环境变量。 |
| [src/training/rgb_check.py](../src/training/rgb_check.py) | 扫描训练图像目录，检查 GDAL 波段颜色解释，确定通道顺序。 |

### 数据目录

| 目录 | 作用 |
|---|---|
| `data/E49Mosaic/` | 原始遥感 GeoTIFF 影像 + 影像范围矢量框 shp。 |
| `data/guangfu/` | 光伏板标注矢量 shp（多边形）。 |
| `data/predictions/` | 推理结果 `*_pred.tif`。 |
| `dataset/` | 语义分割训练数据（image/label 切片对），由 reprocess.py 生成。 |
| `dataset_coco/` | COCO 实例分割格式数据，由 reprocess_coco.py 生成。 |
| `weights/` | 训练权重（best / latest）。 |
| `visuals/` | 各组实验的 loss 曲线与评估可视化对比。 |
| `build/`, `dist/` | PyInstaller 打包的中间产物与最终 reprocess.exe 分发包。 |
