"""Smoke test: FSDP forward/backward for cnn+vit; checks shapes, finite grads, sharded params, and that
FSDP grads/loss match an unsharded reference with identical weights.
  torchrun --nproc_per_node=2 test_forward_backward.py   (or plain python)"""
import copy, torch, torch.distributed as dist, torch.nn.functional as F
from torch.distributed.tensor import DTensor
from shapes.dist import setup, shard_model
from shapes.model import build_model

rank, world, device = setup()
torch.manual_seed(0)
for name, kw in [("cnn", dict(width=16)), ("vit", dict(dim=64, depth=2, heads=4))]:
    ref = build_model(name, 3, **kw).to(device)
    m = copy.deepcopy(ref)
    shard_model(m)
    nshard = sum(isinstance(p, DTensor) for p in m.parameters())
    x = torch.randn(8, 3, 32, 32, device=device); y = torch.randint(0, 3, (8,), device=device)
    out = m(x); assert out.shape == (8, 3), out.shape
    loss = F.cross_entropy(out, y); loss.backward()
    rl = F.cross_entropy(ref(x), y); rl.backward()
    assert torch.isfinite(loss) and abs(loss.item() - rl.item()) < 1e-4, (loss.item(), rl.item())
    maxdiff = 0.0
    for (n, p), (_, q) in zip(m.named_parameters(), ref.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad.to_local()).all(), n
        maxdiff = max(maxdiff, (p.grad.full_tensor() - q.grad).abs().max().item())
    assert maxdiff < 1e-4, maxdiff
    if rank == 0:
        print(f"[{name}] world={world} sharded_params={nshard}/{len(list(m.parameters()))} loss={loss.item():.5f} ref_loss={rl.item():.5f} max_grad_diff_vs_unsharded={maxdiff:.2e} OK")
dist.barrier()
if rank == 0: print("ALL PASSED")
dist.destroy_process_group()
