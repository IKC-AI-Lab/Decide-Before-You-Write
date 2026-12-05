"""Process setup shared by train and decode: torchrun (NCCL) or a single CUDA process."""
from __future__ import annotations

import datetime
import hashlib
import os
from pathlib import Path

import torch
import torch.distributed as dist


def init_process(timeout_hours: float = 8.0):
    """(device, local_rank). Ranks under torchrun are told apart by LOCAL_RANK."""
    if "LOCAL_RANK" in os.environ:
        # Generation runs per rank and all-gathers at the end; a slow rank on a shared GPU
        # would trip NCCL's default 10-minute timeout.
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=timeout_hours))
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank), local_rank
    return torch.device("cuda"), 0


def is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def log(message: str) -> None:
    if is_main():
        print(f"{datetime.datetime.now().strftime('%H:%M:%S')} {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
