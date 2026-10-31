"""Sanity test: forward/backward under FSDP2 for both archs, 1 and 2 ranks (CPU/gloo).
Checks: output shape, finite loss, grads exist & finite for every param, sharded
loss/grads match an unsharded reference, and a few steps reduce loss on a fixed batch.
  python test_fwd_bwd.py            # spawns itself with 1 and 2 ranks
"""
import copy, os, sys
import torch, torch.distributed as dist, torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from model import build_model
from train import shard_model


def worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    for arch in ["vit", "cnn"]:
        torch.manual_seed(0)
        ref = build_model(arch, 3)
        model = copy.deepcopy(ref)
        shard_model(model, None)
        torch.manual_seed(1)
        x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 3, (8,))
        out = model(x)
        assert out.shape == (8, 3), out.shape
        loss = F.cross_entropy(out, y); loss.backward()
        rl = F.cross_entropy(ref(x), y); rl.backward()
        assert torch.isfinite(loss), "loss not finite"
        assert abs(loss.item() - rl.item()) < 1e-4, (loss.item(), rl.item())
        n = 0; maxdiff = 0.0
        for (nm, p), (_, rp) in zip(model.named_parameters(), ref.named_parameters()):
            assert isinstance(p, DTensor) and p.grad is not None, nm
            g = p.grad.full_tensor()
            assert torch.isfinite(g).all(), nm
            maxdiff = max(maxdiff, (g - rp.grad).abs().max().item()); n += 1
        assert maxdiff < 1e-4, maxdiff
        # overfit check
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        first = None
        for _ in range(30):
            opt.zero_grad(); l = F.cross_entropy(model(x), y); l.backward(); opt.step()
            first = first if first is not None else l.item()
        assert l.item() < first, (first, l.item())
        if rank == 0:
            print(f"[world={world}] {arch}: OK params={n} loss={loss.item():.4f} ref_loss={rl.item():.4f} "
                  f"max_grad_diff_vs_unsharded={maxdiff:.2e} overfit {first:.3f}->{l.item():.3f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    for world, port in [(1, 29512), (2, 29513)]:
        mp.spawn(worker, args=(world, port), nprocs=world)
    print("ALL PASSED")
