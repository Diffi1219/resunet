import argparse
import copy
import os
from typing import Any, Dict, Optional

from src.experiment import config_path_for
from src.training.lr_schedule import SCHEDULER_NAMES


DEFAULT_CONFIG: Dict[str, Any] = {
    "model": {
        "name": "ResNet34UNet",
        "in_channels": 3,
        "out_channels": 1,
    },
    "loss": {
        "name": "MixedLoss",
        "alpha": 0.5,
    },
    "optimizer": {
        "name": "AdamW",
        "lr": 1e-4,
        "weight_decay": 0.0,
        "momentum": 0.9,
    },
    "scheduler": {
        "name": "constant",
        "min_lr": 1e-6,
        "log_strength": 9.0,
    },
    "train": {
        "epochs": 50,
        "batch_size": 2,
        "num_workers": 0,
        "seed": 42,
    },
    "runtime": {
        "device": "cuda",
        "amp": False,
    },
    "checkpoint": {
        "save_dir": "weights",
        "save_prefix": "pvseg",
        "auto_resume": True,
    },
    "data": {
        "train_img": "data/dataset/train/image",
        "train_mask": "data/dataset/train/label",
        "val_img": "data/dataset/val/image",
        "val_mask": "data/dataset/val/label",
        "channel_order": "auto",
    },
    "distributed": {
        "enabled": False,
        "backend": "nccl",
        "world_size": 1,
        "rank": 0,
        "local_rank": 0,
        "master_addr": "127.0.0.1",
        "master_port": "29500",
        "find_unused_parameters": False,
    },
    "visualization": {
        "save_dir": "visuals",
    },
}


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_yaml(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required for --config. Install with: pip install pyyaml"
        ) from exc

    with open(path, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f) or {}
    if not isinstance(content, dict):
        raise ValueError("Top-level config must be a dictionary")
    return content


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PV segmentation training")
    parser.add_argument("--config", type=str, help="YAML config path (defaults to the experiment config when available)")
    parser.add_argument("--work-dir", type=str, help="Experiment directory for configurations and outputs")

    parser.add_argument("--model", type=str, default=None, help="Model name, e.g. UNet or ResNet34UNet")
    parser.add_argument("--in-channels", type=int, default=None, help="Model input channels")
    parser.add_argument("--out-channels", type=int, default=None, help="Model output channels")
    parser.add_argument("--encoder-weights", type=str, default=None, help="Local ResNet50 encoder weights")
    parser.add_argument("--loss", type=str, default=None, help="Loss name, e.g. MixedLoss or BCEWithLogits")
    parser.add_argument("--loss-alpha", type=float, default=None, help="Alpha for MixedLoss")
    parser.add_argument("--optimizer", type=str, default=None, help="Optimizer name, e.g. AdamW or SGD")

    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--scheduler", choices=SCHEDULER_NAMES, help="Learning rate schedule")
    parser.add_argument("--min-lr", type=float, help="Final learning rate for cosine or log decay")
    parser.add_argument("--weight-decay", type=float, default=None, help="Weight decay")
    parser.add_argument("--momentum", type=float, default=None, help="Momentum for SGD")

    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Runtime device override")

    parser.add_argument("--train-img", type=str, default=None, help="Training image directory")
    parser.add_argument("--train-mask", type=str, default=None, help="Training mask directory")
    parser.add_argument("--val-img", type=str, default=None, help="Validation image directory")
    parser.add_argument("--val-mask", type=str, default=None, help="Validation mask directory")
    parser.add_argument(
        "--channel-order",
        choices=["auto", "rgb", "bgr"],
        default=None,
        help="Channel order policy for 3-band image loading",
    )

    parser.add_argument("--save-dir", type=str, default=None, help="Checkpoint directory")
    parser.add_argument("--save-prefix", type=str, default=None, help="Checkpoint filename prefix")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--auto-resume", dest="auto_resume", action="store_true")
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    parser.set_defaults(auto_resume=None)

    parser.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel")
    parser.add_argument("--dist-backend", type=str, default=None, help="Distributed backend, e.g. nccl/gloo")
    parser.add_argument("--world-size", type=int, default=None, help="Total number of ranks")
    parser.add_argument("--rank", type=int, default=None, help="Global rank")
    parser.add_argument("--local-rank", type=int, default=None, help="Local rank on current node")
    parser.add_argument("--master-addr", type=str, default=None, help="Master node address")
    parser.add_argument("--master-port", type=str, default=None, help="Master node port")
    parser.add_argument("--find-unused-parameters", action="store_true", help="Enable DDP unused parameter search")

    parser.add_argument("--no-viz", action="store_true", help="Disable training visualization output")

    return parser


def _set_if_not_none(config: Dict[str, Any], section: str, key: str, value: Any) -> None:
    if value is not None:
        config[section][key] = value


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)

    config_path = config_path_for(args.config, args.work_dir)
    if config_path:
        yaml_cfg = _load_yaml(config_path)
        _deep_update(config, yaml_cfg)

    _set_if_not_none(config, "model", "name", args.model)
    _set_if_not_none(config, "model", "in_channels", args.in_channels)
    _set_if_not_none(config, "model", "out_channels", args.out_channels)
    _set_if_not_none(config, "model", "encoder_weights", args.encoder_weights)
    if args.model and args.model.lower() not in {"resnet50unet", "resnet50_unet"} and args.encoder_weights is None:
        config["model"].pop("encoder_weights", None)
    _set_if_not_none(config, "loss", "name", args.loss)
    _set_if_not_none(config, "loss", "alpha", args.loss_alpha)

    _set_if_not_none(config, "optimizer", "name", args.optimizer)
    _set_if_not_none(config, "optimizer", "lr", args.lr)
    _set_if_not_none(config, "optimizer", "weight_decay", args.weight_decay)
    _set_if_not_none(config, "optimizer", "momentum", args.momentum)
    _set_if_not_none(config, "scheduler", "name", args.scheduler)
    _set_if_not_none(config, "scheduler", "min_lr", args.min_lr)

    _set_if_not_none(config, "train", "epochs", args.epochs)
    _set_if_not_none(config, "train", "batch_size", args.batch_size)
    _set_if_not_none(config, "train", "num_workers", args.num_workers)
    _set_if_not_none(config, "train", "seed", args.seed)

    _set_if_not_none(config, "runtime", "device", args.device)

    _set_if_not_none(config, "data", "train_img", args.train_img)
    _set_if_not_none(config, "data", "train_mask", args.train_mask)
    _set_if_not_none(config, "data", "val_img", args.val_img)
    _set_if_not_none(config, "data", "val_mask", args.val_mask)
    _set_if_not_none(config, "data", "channel_order", args.channel_order)

    _set_if_not_none(config, "checkpoint", "save_dir", args.save_dir)
    _set_if_not_none(config, "checkpoint", "save_prefix", args.save_prefix)
    if args.auto_resume is not None:
        config["checkpoint"]["auto_resume"] = args.auto_resume

    if args.ddp:
        config["distributed"]["enabled"] = True
    _set_if_not_none(config, "distributed", "backend", args.dist_backend)
    _set_if_not_none(config, "distributed", "world_size", args.world_size)
    _set_if_not_none(config, "distributed", "rank", args.rank)
    _set_if_not_none(config, "distributed", "local_rank", args.local_rank)
    _set_if_not_none(config, "distributed", "master_addr", args.master_addr)
    _set_if_not_none(config, "distributed", "master_port", args.master_port)
    if args.find_unused_parameters:
        config["distributed"]["find_unused_parameters"] = True

    if args.no_viz:
        config.setdefault("visualization", {})
        config["visualization"]["disabled"] = True

    config["resume"] = args.resume
    return config


def parse_and_load_config(argv: Optional[list] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return load_config(args)
