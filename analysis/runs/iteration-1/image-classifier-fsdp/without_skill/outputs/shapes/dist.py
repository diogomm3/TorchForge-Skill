import os

import torch
import torch.distributed as dist

try:
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy  # FSDP2
except ImportError:  # older torch
    from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy

from .model import WRAP_CLASSES


def setup():
    """Works under torchrun (multi-proc) or plain `python` (single proc, still goes through FSDP code path)."""
    if "RANK" not in os.environ:
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    cuda = torch.cuda.is_available()
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    if cuda:
        torch.cuda.set_device(local)
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    return rank, world, torch.device("cuda", local) if cuda else torch.device("cpu")


def shard_model(model, bf16=False):
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if bf16 else None
    kw = {"mp_policy": mp} if mp else {}
    for m in model.modules():  # shard per block, then root
        if isinstance(m, WRAP_CLASSES):
            fully_shard(m, **kw)
    fully_shard(model, **kw)
    return model


def all_reduce_sum(t):
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t
