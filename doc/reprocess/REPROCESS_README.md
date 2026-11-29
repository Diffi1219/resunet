# reprocess 使用与流程说明

本文档对应文件：src/reprocess.py

## 1. 脚本目标

reprocess.py 完成以下工作：
1. 遍历 data 下各个场景目录（如 E49Mosaic、E50Mosaic）。
2. 用影像 shp 与光伏标签 shp 做空间重叠配对。
3. 在 ReCliped 目录中找到对应同名 tif。
4. 生成切片并按 train/test/val 精确比例划分输出到 data/dataset。
5. 使用多线程提升处理速度（清单构建和写入两个阶段都并行）。

## 2. 全局配置说明

### 2.1 路径相关

- DATA_ROOT = "../data"
  - 数据根目录。
  - 程序会遍历该目录下每个一级子目录作为一个 case。

- RECLIP_DIR_CANDIDATES = ("ReCliped", "ReClipped", "recliped", "reclipped")
  - 每个 case 内用于查找影像 tif 的目录名候选。

- IMAGE_SHP_NAME = None
  - 影像 shp 名称。
  - 设为 None 时：自动收集 case 目录内所有 shp，再过滤出与 ReCliped 中 tif 同名的 shp。
  - 设为具体文件名时：按该文件名检索。

- IMAGE_SHP_SEARCH_ROOTS = ()
  - 影像 shp 的额外检索根目录（可选）。

- LABEL_SHP_NAME = None
  - 标签 shp 名称。
  - 设为 None 时：递归检索标签根目录下所有 shp。

- LABEL_SHP_SEARCH_ROOTS = ("../data/guangfu",)
  - 标签 shp 外部目录。
  - 当前默认指向 data/guangfu。

- OUTPUT_DATASET_DIR = "../data/dataset"
  - 最终输出数据集根目录。

### 2.2 切片与采样

- PATCH_SIZE = 512
  - 切片大小。

- OVERLAP = 0
  - 邻接切片重叠像素。

- BACKGROUND_KEEP_RATIO = 0.00
  - 纯背景切片保留比例。
  - 0.00 表示纯背景基本不保留。

### 2.3 并发与随机性

- MAX_WORKERS = 2
  - 线程池并发数。

- RANDOM_SEED = 42
  - 保证切分与采样可复现。

### 2.4 数据划分

- TRAIN_RATIO = 0.7
- TEST_RATIO = 0.2
- VAL_RATIO = 0.1

总和必须为 1.0。脚本使用精确整数切分，不可整除时使用最大余数法分配剩余样本。

### 2.5 清理输出

- CLEAN_OUTPUT_DIRS = False
  - 每次运行前清空 OUTPUT_DATASET_DIR。

### 2.6 断点续跑与清单

- 输出目录下会生成清单文件：`.reprocess_manifest.json`。
- 清单包含 `completed` 与 `failed` 两个列表，单位为 tif 绝对路径。
- 续跑规则：
  - 仅跳过 `completed` 中的 tif。
  - 对未完成的 tif，在处理前会清理旧切片残留（按 `{case}_{tif}_` 前缀删除）。
  - 若发生异常，tif 会记入 `failed`，下次运行仍会重新处理。
- 若配置参数变更导致清单参数不一致，清单会失效并提示全量重跑。

## 3. 地址解析逻辑（非常重要）

脚本中的相对路径不是相对终端当前目录，而是相对 src/reprocess.py 所在目录解析。

即：
- "../data" -> 项目根目录下 data
- "../data/guangfu" -> 项目根目录下 data/guangfu

## 4. 处理流程

1. 扫描 DATA_ROOT 下每个 case：遍历子目录，跳过 processed/dataset/predictions/raw 等非 case 目录。
2. 在 case 中定位 ReCliped 目录并在其中收集 tif；如果没有找到 ReCliped 或其中没有 tif，则跳过该 case。
3. 收集光伏板标签 shp：默认从 LABEL_SHP_SEARCH_ROOTS 递归查找；若配置了 LABEL_SHP_NAME，则优先按固定文件名解析。
4. 收集影像 shp（单 tif）：默认从 case 目录（及 IMAGE_SHP_SEARCH_ROOTS）收集；当 IMAGE_SHP_NAME 为 None 时，仅保留与 tif 同名的 shp。
5. 按重叠关系配对：
  - 若存在影像 shp：用影像 shp 与标签 shp 做空间重叠，匹配到的影像 shp 映射到同名 tif。
  - 若没有影像 shp：直接用 tif 的外框与标签 shp 做重叠判断，重叠的 tif 进入处理列表。
6. 构建切片清单（并行）：逐 tif 生成可切片的坐标列表，先通过标签掩膜筛掉纯背景窗口（受 BACKGROUND_KEEP_RATIO 控制）。
7. 精确分配 train/test/val：对每张 tif 内部的切片做确定性打乱与配比切分（由 RANDOM_SEED 和配比决定），保证切分可复现。
8. 写入 data/dataset/train|test|val/image|label（并行）：将影像与标签切片分别写入 image/ 与 label/ 目录，文件名包含 case、tif 名称与全局编号。

## 5. 当前数据可处理性预检结论

已在当前工作区做预检（未执行完整全量切片写出）：

- 发现有效任务数量：4
- 具体任务：
  - E49Mosaic / K45D005005.tif
  - E49Mosaic / K45D005007.tif
  - E50Mosaic / K45D005005.tif
  - E50Mosaic / K45D005007.tif
- 每个任务都成功关联到标签 shp（数量为 1）
- 每张 tif 可正常打开并读取尺寸（25199 x 16866）

结论：当前 reprocess.py 可以直接处理当前 data 目录结构。

## 6. 运行方式

在项目根目录执行：

conda activate rs_env
python src/reprocess.py --config configs/train_default.yaml


参数优先级：命令行参数 > YAML 配置文件 > 代码默认值。

如需续跑，请确保 `CLEAN_OUTPUT_DIRS = False` 或命令行使用 `--no-clean-output-dirs`。

常用命令行参数（均可覆盖对应全局配置）：

- `--data-root`：数据根目录（覆盖 DATA_ROOT）。
- `--output-dataset-dir`：输出数据集目录（覆盖 OUTPUT_DATASET_DIR）。
- `--label-shp-root`：标签 shp 目录（覆盖 LABEL_SHP_SEARCH_ROOTS）。
- `--max-workers`：线程池并发数（覆盖 MAX_WORKERS）。
- `--clean-output-dirs` / `--no-clean-output-dirs`：是否在运行前清空输出目录。

## 7. 备注

如果出现 PROJ 相关警告（例如 proj_identify），通常是运行环境的投影库路径提示，不一定阻塞处理流程。
若后续遇到坐标转换异常，再补充设置 PROJ_LIB 或修复环境变量。

