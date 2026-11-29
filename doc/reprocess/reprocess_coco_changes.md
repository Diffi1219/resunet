# COCO 格式简介

COCO 是目标检测/实例分割常用的数据集格式，核心是一组统一的 JSON 标注文件和图像目录。JSON 里包含三类数据：

### 为什么需要 COCO 格式

COCO 是深度学习检测/分割任务的事实标准之一，统一格式带来以下好处：

- 兼容主流框架与工具链（如 Detectron2、MMDetection、YOLOv8 等）
- 便于统一训练、评测与可视化
- 能表达目标检测、实例分割等多种任务
- 方便多类别扩展与数据集维护

### COCO 能做什么

使用 COCO 格式数据集可以直接用于：

- 目标检测训练（bbox）
- 实例分割训练（segmentation）
- 标注可视化与质量检查
- 不同框架之间的数据互通

### images 字段

每一项对应一张图像：

- id: 图像唯一编号（annotations.image_id 与它关联）
- file_name: 图像相对路径（相对 images 根目录）
- width: 图像宽度（像素）
- height: 图像高度（像素）

### annotations 字段

每一项对应一个目标实例（一个对象），这里的一个实例就是手工标注的一个多边形：

- id: 标注唯一编号
- image_id: 该标注属于哪张图像（对应 images.id）
- category_id: 类别编号（对应 categories.id）
- segmentation: 实例分割多边形，格式为 [x1, y1, x2, y2, ...]，可以是多个多边形数组
- bbox: 外接框，格式为 [x_min, y_min, width, height]，单位像素
- area: 实例面积（像素面积）
- iscrowd: 是否为群体标注（0 表示普通实例）

### categories 字段

类别定义列表：

- id: 类别编号
- name: 类别名称
- supercategory: 可选的上层类别名称

本项目生成的是实例分割 COCO：每个 shp 中的对象会对应一个 annotation，segmentation 为多边形坐标序列。

# reprocess_coco 改动说明与使用指南

## 改动说明

本次修改将切片流程与 COCO 实例分割标注生成合并为一个步骤，避免二次扫描与重复 I/O。

核心改动点如下：

- 输出结构调整为 COCO 习惯目录：
  - images/{train|test|val}/ 下保存切片图像
  - annotations/instances_{split}.json 保存对应标注
- COCO JSON 实时生成：切片时直接生成 images + annotations 记录
- 实例分割：使用 shp 中的多边形对象作为 COCO segmentation
- 续跑支持：如果不清空输出目录，会自动读取旧 COCO JSON 并移除重复切片
- 默认不再输出 mask 切片（需要可开启）

## 与原 reprocess 的逻辑差异

下面是与原始 reprocess 流程的逐项对比，便于把控改动影响：

1. 输出结构变化
  - 原流程：dataset/{split}/image 与 dataset/{split}/label（mask tifs）
  - 新流程：images/{split} + annotations/instances_{split}.json（COCO 标注）

2. 标注形式变化
  - 原流程：每个切片对应一个二值 mask（像素级语义分割）
  - 新流程：每个手工多边形对象对应一个 COCO annotation（实例分割）

3. 标注生成逻辑变化
  - 原流程：将 shp 栅格化为整幅 mask，再裁切成 patch mask
  - 新流程：对每个 patch 直接与 shp 多边形做相交，并生成 segmentation/bbox/area

4. 保存时机变化
  - 原流程：写入图像切片 + mask 切片
  - 新流程：写入图像切片 + COCO JSON 记录（annotations）

5. 续跑处理变化
  - 原流程：删除旧切片文件（按 tif 前缀）
  - 新流程：删除旧切片文件 + 清理 COCO JSON 中对应的 images/annotations

6. 训练任务适配变化
  - 原流程：适用于语义分割训练
  - 新流程：适用于目标检测与实例分割训练

7. 可选保留内容
  - 原流程：必然输出 mask tifs
  - 新流程：mask tifs 变为可选（SAVE_MASK_TIFS 控制）

## COCO 生成使用的工具与标准保障

### 使用的工具/库

本实现没有依赖外部 COCO 转换工具，完全基于已有的 GDAL/OGR 流程：

- GDAL/OGR: 读取 shp、多边形相交、坐标变换
- numpy: 基本数组处理与统计
- json: 写出 COCO 标注文件

注意：这里不是先生成 mask 再“反推” COCO，而是直接用 shp 多边形生成 COCO segmentation。

### 如何确保符合 COCO 标准

生成的 JSON 严格包含 COCO 必要字段，并遵守标准格式：

- images: 每个切片一条记录，包含 id、file_name、width、height
- annotations: 每个手工多边形对象生成一条记录
  - segmentation: 多边形序列，格式为 [x1, y1, x2, y2, ...]
  - bbox: [x_min, y_min, width, height]
  - area: 多边形面积
  - image_id/category_id/iscrowd: 与 COCO 规范一致
- categories: id/name/supercategory 定义齐全

另外还做了以下一致性保证：

- 每个切片都会在 images 中登记（即使没有 annotation）
- image_id 与 annotation.image_id 一一对应
- 续跑时会先清理旧 images/annotations，避免重复或错配

## 输出结构示例

```
OUTPUT_DATASET_DIR/
  images/
    train/
    test/
    val/
  annotations/
    instances_train.json
    instances_test.json
    instances_val.json
```

## 参数与配置修改

### 1. 代码内全局变量

在 src/reprocess_coco.py 顶部配置区可以直接修改：

- DATA_ROOT: 数据根目录
- LABEL_SHP_SEARCH_ROOTS: 标签 shp 搜索目录
- OUTPUT_DATASET_DIR: 输出目录
- PATCH_SIZE / OVERLAP: 切片参数
- TRAIN_RATIO / TEST_RATIO / VAL_RATIO: 划分比例
- SAVE_MASK_TIFS: 是否保留 mask 切片
- COCO_CATEGORIES: 类别列表（顺序即 category_id）

示例：

```python
COCO_CATEGORIES = [
    {"id": 1, "name": "光伏板", "supercategory": "object"},
]
```

### 2. 命令行参数

脚本支持以下参数：

- --config: YAML 配置路径（读取 reprocess 节）
- --data-root: 输入数据根目录
- --output-dataset-dir: 输出数据集目录
- --label-shp-root: 标签 shp 根目录（可多次传入）
- --max-workers: 并发线程数
- --clean-output-dirs: 运行前清空输出目录
- --no-clean-output-dirs: 运行前不清空输出目录

示例：

```
python src/reprocess_coco.py \
  --data-root ../data \
  --output-dataset-dir ../data/dataset \
  --label-shp-root ../data/guangfu \
  --max-workers 4 \
  --clean-output-dirs
```

### 3. YAML 配置

支持 YAML 配置，字段位于 reprocess 节点，示例：

```yaml
reprocess:
  data_root: ../data
  output_dataset_dir: ../data/dataset
  label_shp_roots:
    - ../data/guangfu
  patch_size: 512
  overlap: 0
  background_keep_ratio: 0.0
  max_workers: 4
  random_seed: 42
  train_ratio: 0.7
  test_ratio: 0.2
  val_ratio: 0.1
  clean_output_dirs: false
```

调用方式：

```
python src/reprocess_coco.py --config configs/train_default.yaml
```

注意：
- YAML 只会覆盖代码内的默认值
- 命令行参数优先级高于 YAML

## 输出说明

- 所有切片图像会写入 images/{split}
- COCO JSON 会写入 annotations/instances_{split}.json
- 每个切片都会在 JSON 的 images 中出现
- annotations 按 shp 中每个对象生成一个实例

## 常见问题

1. Q: 没有生成 annotations？
   A: 可能是 shp 与切片范围无重叠，或标签为空。

2. Q: COCO JSON 里的图像数和文件数不一致？
   A: 续跑模式下会清理重复记录；文件保存失败或人工操作会导致差异。

3. Q: osgeo 无法导入？
   A: 需要安装 GDAL 并确保 Python 环境包含 osgeo 包。
