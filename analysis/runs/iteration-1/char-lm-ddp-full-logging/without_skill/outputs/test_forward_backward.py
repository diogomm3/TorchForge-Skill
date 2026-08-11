"""Pre-launch sanity checks (CPU, tiny). Run: python test_forward_backward.py [--ddp]
Checks: shapes, initial loss ~ ln(V), finite grads on ALL params, causality, overfit one batch,
and (with torchrun) that DDP ranks keep identical weights after steps."""
import math, sys, os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from model import GPT, GPTConfig
from data import CharData

def check(c, msg):
    print(("PASS " if c else "FAIL ") + msg, flush=True)
    if not c: sys.exit(1)

ddp = "RANK" in os.environ
if ddp: dist.init_process_group("gloo")
rank = int(os.environ.get("RANK", 0))
torch.manual_seed(0)
d = CharData(os.path.join(os.path.dirname(os.path.abspath(__file__)), "input.txt"))
cfg = GPTConfig(d.vocab_size, 32, 2, 2, 64, 0.0)
m = GPT(cfg)
gen = torch.Generator().manual_seed(rank)
x, y = d.batch("train", 8, 32, gen, "cpu")

logits, loss = m(x, y)
if rank == 0:
    check(logits.shape == (8, 32, d.vocab_size), f"logits shape {tuple(logits.shape)}")
    check(abs(loss.item() - math.log(d.vocab_size)) < 0.3, f"init loss {loss.item():.4f} ~ ln(V)={math.log(d.vocab_size):.4f}")
    loss.backward()
    bad = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    check(not bad, f"all {sum(1 for _ in m.parameters())} params have finite grads {bad}")
    zero = [n for n, p in m.named_parameters() if p.grad.abs().sum() == 0 and not n.endswith("bias")]
    check(not zero, f"no all-zero weight grads {zero}")
    m.zero_grad()
    m.eval(); x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % d.vocab_size
    check(torch.allclose(m(x)[0][:, :-1], m(x2)[0][:, :-1], atol=1e-5), "causal: changing last token leaves earlier logits unchanged")
    m.train()
    m0 = GPT(cfg); opt = torch.optim.AdamW(m0.parameters(), lr=3e-3); l0 = None
    for i in range(60):
        _, l = m0(x, y); opt.zero_grad(); l.backward(); opt.step(); l0 = l0 or l.item()
    check(l.item() < 0.5 * l0, f"overfit single batch: {l0:.3f} -> {l.item():.3f}")

if ddp:
    dm = DDP(GPT(cfg)); opt = torch.optim.AdamW(dm.parameters(), lr=1e-3)
    for _ in range(3):
        xb, yb = d.batch("train", 8, 32, gen, "cpu"); _, l = dm(xb, yb); opt.zero_grad(); l.backward(); opt.step()
    flat = torch.cat([p.detach().flatten() for p in dm.parameters()])
    ref = flat.clone(); dist.broadcast(ref, 0)
    check(torch.equal(flat, ref) or torch.allclose(flat, ref, atol=1e-7), f"[rank {rank}] DDP weights in sync with rank 0")
    dist.destroy_process_group()
if rank == 0: print("ALL CHECKS PASSED")
