import os
import torch
import torch.distributed as dist


def setup():
    """Works under torchrun (multi-GPU) and plain `python` (single process)."""
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.set_device(local)
        dist.init_process_group("nccl" if cuda else "gloo")
    else:
        rank, world, local = 0, 1, 0
        cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local}" if cuda else "cpu")
    return ddp, rank, world, local, device


def cleanup():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def allreduce_sum(t):
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t
