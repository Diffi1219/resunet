import os
from datetime import timedelta
from typing import Dict

import torch
import torch.distributed as dist


def init_distributed(config: Dict) -> Dict:
    dist_cfg = config["distributed"]

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_distributed = bool(dist_cfg.get("enabled", False) or env_world_size > 1)

    if not use_distributed:
        return {
            "enabled": False,
            "rank": 0,
            "world_size": 1,
            "local_rank": 0,
            "device": torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu"),
        }

    if not torch.cuda.is_available():
        raise RuntimeError("DDP currently requires CUDA in this training script")

    os.environ.setdefault("MASTER_ADDR", str(dist_cfg.get("master_addr", "127.0.0.1")))
    os.environ.setdefault("MASTER_PORT", str(dist_cfg.get("master_port", "29500")))

    rank = int(os.environ.get("RANK", dist_cfg.get("rank", 0)))
    world_size = int(os.environ.get("WORLD_SIZE", dist_cfg.get("world_size", 1)))
    local_rank = int(os.environ.get("LOCAL_RANK", dist_cfg.get("local_rank", 0)))

    backend = dist_cfg.get("backend", "nccl")
    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=30),
        )

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    return {
        "enabled": True,
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "device": device,
    }


def is_main_process(dist_info: Dict) -> bool:
    return dist_info.get("rank", 0) == 0


def barrier(dist_info: Dict) -> None:
    if dist_info.get("enabled", False) and dist.is_initialized():
        dist.barrier()


def cleanup_distributed(dist_info: Dict) -> None:
    if dist_info.get("enabled", False) and dist.is_initialized():
        dist.destroy_process_group()
