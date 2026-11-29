# 训练重构说明（train.py + src/training）

## 1. train.py 当前执行逻辑

入口在 [train.py](train.py#L215)，整体流程如下：

1. 解析配置
- 读取默认配置、YAML 配置和命令行参数覆盖，来自 [src/training/config.py](src/training/config.py#L141)。
- 参数优先级：默认值 < YAML 文件 < 命令行。

2. 初始化分布式与设备
- 根据配置或环境变量判断是否启用 DDP，来自 [src/training/distributed.py](src/training/distributed.py#L9)。
- 自动得到 rank、world_size、local_rank 和 device。

3. 固定随机种子
- 在 [train.py](train.py#L24) 执行，DDP 下会加 rank 偏移。

4. RGB 通道顺序检查
- 启动时抽检训练目录第一张 tif，打印通道解释和最终采用顺序，见 [train.py](train.py#L44) 与 [src/training/rgb_check.py](src/training/rgb_check.py#L48)。

5. 构建数据集与 DataLoader
- 读取 [src/dataset.py](src/dataset.py#L42) 的数据集。
- DDP 模式自动使用 DistributedSampler，见 [train.py](train.py#L95)。

6. 构建模型、损失、优化器
- 由工厂统一创建，见 [src/training/factories.py](src/training/factories.py#L33)、[src/training/factories.py](src/training/factories.py#L42)、[src/training/factories.py](src/training/factories.py#L53)。
- DDP 模式会把模型包装为 DDP，见 [train.py](train.py#L194)。

7. 自动续训或指定续训
- 默认会尝试加载 latest（可关闭），逻辑在 [src/training/checkpoint.py](src/training/checkpoint.py#L61) 和 [train.py](train.py#L233)。
- 若传入 --resume，优先使用指定路径。

8. 训练与验证循环
- 每轮训练见 [train.py](train.py#L126)，验证见 [train.py](train.py#L160)。
- DDP 下 loss 会 all_reduce 汇总，见 [train.py](train.py#L116)。

9. 保存 latest + best
- 每个 epoch 保存 latest；若验证集更优则更新 best，见 [train.py](train.py#L283) 与 [src/training/checkpoint.py](src/training/checkpoint.py#L23)。

10. 训练结束清理分布式进程
- 见 [src/training/distributed.py](src/training/distributed.py#L65)。

## 2. 命令行如何直接指定参数

### 2.1 最常用命令

1. 默认训练（读取 configs/train_default.yaml）

    python train.py

2. 指定配置文件

    python train.py --config configs/train_default.yaml

3. 覆盖模型/损失/优化器/超参

    python train.py --model UNet --loss MixedLoss --optimizer AdamW --lr 1e-4 --batch-size 4 --epochs 100

4. 覆盖数据路径

    python train.py --train-img data/dataset/train/image --train-mask data/dataset/train/label --val-img data/dataset/val/image --val-mask data/dataset/val/label

5. 控制通道顺序

    python train.py --channel-order auto
    python train.py --channel-order rgb
    python train.py --channel-order bgr

6. 续训相关

    python train.py --resume weights/pvseg_latest.pth
    python train.py --no-auto-resume
    python train.py --auto-resume

7. 单机多卡 DDP（例如 5 卡）

    torchrun --nproc_per_node=5 train.py --ddp

8. 多机多卡 DDP（示例）

    torchrun --nnodes=2 --nproc_per_node=5 --node_rank=0 --master_addr=10.0.0.1 --master_port=29500 train.py --ddp

### 2.2 可用参数总览

来自 [src/training/config.py](src/training/config.py#L87) 的 argparse：

- 配置文件：--config
- 模型与损失：--model, --loss, --loss-alpha
- 优化器：--optimizer, --lr, --weight-decay, --momentum
- 训练：--epochs, --batch-size, --num-workers, --seed, --device
- 数据：--train-img, --train-mask, --val-img, --val-mask, --channel-order
- 检查点：--save-dir, --save-prefix, --resume, --auto-resume, --no-auto-resume
- 分布式：--ddp, --dist-backend, --world-size, --rank, --local-rank, --master-addr, --master-port, --find-unused-parameters

## 3. src/training 文件夹是做什么的

是训练系统的功能模块目录，目的是把 train.py 从“大脚本”拆成“可组合组件”。

模块职责：

1. [src/training/config.py](src/training/config.py)
- 配置默认值、YAML 读取、命令行解析、参数合并。

2. [src/training/factories.py](src/training/factories.py)
- 模型工厂、损失工厂、优化器工厂。

3. [src/training/distributed.py](src/training/distributed.py)
- DDP 初始化、主进程判断、进程清理。

4. [src/training/checkpoint.py](src/training/checkpoint.py)
- latest/best 检查点保存、自动恢复路径解析、加载。

5. [src/training/rgb_check.py](src/training/rgb_check.py)
- 训练前 RGB/BGR 自动探测和策略解析。

## 4. train.py 运行时是否调用 src/training

会调用，而且是核心依赖。

在 [train.py](train.py#L13) 到 [train.py](train.py#L21) 已直接 import 了 src/training 里的模块，因此 train.py 运行时会用到该目录中的逻辑。没有 src/training，当前 train.py 无法按重构后的方式运行。

## 5. 默认配置文件

默认配置文件在 [configs/train_default.yaml](configs/train_default.yaml)。
如果不传 --config，train.py 也会默认尝试读取这个文件。
