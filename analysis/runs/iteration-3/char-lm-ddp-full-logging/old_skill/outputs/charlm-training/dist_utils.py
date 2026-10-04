"""Process-group setup, seeding and model wrapping (DDP and FSDP2).

Everything works identically for a single process (`python train.py`), for
`torchrun --nproc_per_node=N`, and for multi-node torchrun. When no GPU is
present the code uses the gloo backend on CPU, which is what makes the smoke
test and the distributed checks runnable anywhere.
"""

import dataclasses
import os
import random
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import parallel


@dataclasses.dataclass
class DistInfo:
    """Description of this process within the distributed job.

    Attributes:
        rank: Global rank of this process.
        local_rank: Rank within the node (selects the GPU).
        world_size: Total number of processes.
        device: Device this process computes on.
        backend: Process-group backend, `nccl` or `gloo`.
    """

    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str

    @property
    def is_main(self) -> bool:
        """Whether this is rank 0, the only rank that logs and writes files."""
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        """Whether more than one process takes part in the job."""
        return self.world_size > 1


def setup_distributed() -> DistInfo:
    """Initialises the process group from torchrun environment variables.

    Returns:
        The `DistInfo` for this process.
    """
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend=backend, device_id=device if use_cuda else None)
    if use_cuda:
        # TF32 gives a large speed-up on Ampere+ for any remaining fp32 matmul.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return DistInfo(rank, local_rank, world_size, device, backend)


def cleanup() -> None:
    """Synchronises all ranks and destroys the process group."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def seed_everything(seed: int, rank_offset: int = 0) -> None:
    """Seeds Python, NumPy and PyTorch (CPU and CUDA).

    Use the same `seed` on every rank for identical model initialisation. Pass
    `rank_offset=rank` only for randomness that must differ per rank, such as
    data augmentation.

    Args:
        seed: Base seed.
        rank_offset: Added to the seed.
    """
    value = seed + rank_offset
    random.seed(value)
    np.random.seed(value % (2**32 - 1))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def barrier() -> None:
    """Blocks until every rank reaches this point (no-op if not distributed)."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Sums a tensor across ranks in place.

    Args:
        tensor: Tensor on this rank's device.

    Returns:
        The same tensor, now holding the sum over all ranks.
    """
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def amp_dtype(precision: str) -> Optional[torch.dtype]:
    """Maps a precision name to an autocast dtype.

    Args:
        precision: `bf16`, `fp16` or `fp32`.

    Returns:
        The matching dtype, or None for fp32 (no autocast).
    """
    return {"bf16": torch.bfloat16, "fp16": torch.float16,
            "fp32": None}[precision]


def wrap_model(model: nn.Module, cfg: Any, info: DistInfo) -> nn.Module:
    """Wraps a model for the configured distributed strategy.

    The returned module is used for forward/backward and for state-dict
    handling.

    * `ddp`: `DistributedDataParallel` when `world_size > 1`; a single process
      just uses the bare module so the same script runs anywhere.
    * `fsdp`: FSDP2 `fully_shard`, applied first to each block returned by the
      model's optional `fsdp_units()` method (so parameters are all-gathered
      one block at a time) and then to the root module.

    Args:
        model: The freshly built model (on CPU or the target device).
        cfg: The `Config`; uses `strategy`, `precision` and
            `find_unused_parameters`.
        info: Distributed environment description.

    Returns:
        The wrapped module.

    Raises:
        ValueError: If `fp16` is combined with FSDP.
    """
    model = model.to(info.device)
    if cfg.strategy == "ddp":
        if info.distributed:
            kwargs: dict[str, Any] = dict(
                find_unused_parameters=cfg.find_unused_parameters,
                gradient_as_bucket_view=True)
            if info.device.type == "cuda":
                kwargs["device_ids"] = [info.local_rank]
            model = parallel.DistributedDataParallel(model, **kwargs)
        return model

    # FSDP2 path. Imported lazily: it is unused for DDP runs.
    from torch.distributed import device_mesh  # pylint: disable=C0415
    from torch.distributed import fsdp  # pylint: disable=C0415

    if cfg.precision == "fp16":
        raise ValueError(
            "FSDP2 supports bf16/fp32; use strategy=ddp for fp16 (GradScaler).")
    mesh = device_mesh.init_device_mesh(info.device.type, (info.world_size,))
    shard_kwargs: dict[str, Any] = {"mesh": mesh}
    dtype = amp_dtype(cfg.precision)
    if dtype is not None:
        shard_kwargs["mp_policy"] = fsdp.MixedPrecisionPolicy(
            param_dtype=dtype, reduce_dtype=torch.float32)
    units = model.fsdp_units() if hasattr(model, "fsdp_units") else []
    for unit in units:
        fsdp.fully_shard(unit, **shard_kwargs)
    fsdp.fully_shard(model, **shard_kwargs)
    return model
