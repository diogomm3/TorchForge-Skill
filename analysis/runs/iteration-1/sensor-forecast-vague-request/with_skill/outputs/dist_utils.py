"""Process-group setup, seeding, and model wrapping (DDP / FSDP2).

Everything works identically for: a single process (`python train.py`),
`torchrun --nproc_per_node=N`, and multi-node torchrun. CPU + gloo is used when
no GPU is present, which is what makes the smoke test runnable anywhere.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def setup_distributed() -> DistInfo:
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, device_id=device if use_cuda else None)
    if use_cuda:
        # TF32 is a free ~2x on Ampere+ for any fp32 matmul that remains
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return DistInfo(rank, local_rank, world, device, backend)


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def seed_everything(seed: int, rank_offset: int = 0):
    """Same `seed` on every rank => identical model init (DDP also broadcasts rank 0 anyway).
    Pass rank_offset=rank for things that must differ per rank (augmentation)."""
    s = seed + rank_offset
    random.seed(s)
    np.random.seed(s % (2**32 - 1))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def broadcast_object(obj, src: int = 0):
    if dist.is_available() and dist.is_initialized():
        box = [obj]
        dist.broadcast_object_list(box, src=src)
        return box[0]
    return obj


def amp_dtype(precision: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]


def wrap_model(model: torch.nn.Module, cfg, info: DistInfo) -> torch.nn.Module:
    """Return the module used for forward/backward AND for state-dict handling.

    ddp  -> DistributedDataParallel (only when world_size > 1; a single process
            just uses the bare module so the same script runs anywhere).
    fsdp -> FSDP2 `fully_shard`, applied per-block first (so parameters are
            all-gathered one block at a time) and then to the root. Models can
            expose `fsdp_units()` returning the repeated blocks (e.g.
            `list(self.blocks)`); without it the whole model is one unit, which
            works but saves much less memory.
    """
    model = model.to(info.device)
    if cfg.strategy == "ddp":
        if info.distributed:
            from torch.nn.parallel import DistributedDataParallel as DDP
            kw = dict(find_unused_parameters=cfg.find_unused_parameters, gradient_as_bucket_view=True)
            if info.device.type == "cuda":
                kw["device_ids"] = [info.local_rank]
            model = DDP(model, **kw)
        return model

    # ---- FSDP2 ----
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if cfg.precision == "fp16":
        raise ValueError("FSDP2 path supports bf16/fp32; use strategy=ddp for fp16 (GradScaler).")
    mesh = init_device_mesh(info.device.type, (info.world_size,))
    kw = {"mesh": mesh}
    dt = amp_dtype(cfg.precision)
    if dt is not None:
        kw["mp_policy"] = MixedPrecisionPolicy(param_dtype=dt, reduce_dtype=torch.float32)
    units = model.fsdp_units() if hasattr(model, "fsdp_units") else []
    for u in units:
        fully_shard(u, **kw)
    fully_shard(model, **kw)
    return model


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") and isinstance(
        model, torch.nn.parallel.DistributedDataParallel) else model
