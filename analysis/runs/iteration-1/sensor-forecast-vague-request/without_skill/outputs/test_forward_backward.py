"""Sanity checks: shapes, finite loss/grads, every param gets grad, can overfit a tiny batch, no split leakage."""
import torch
from forecast.data import load_csv, split_and_normalize, WindowDataset
from forecast.model import Forecaster, count_params

x, cols = load_csv("sensors.csv")
z, tr, va, te, mean, std = split_and_normalize(x, 0.7, 0.15)
print("sensors:", cols, "rows:", len(x), "splits:", tr, va, te)
assert abs(z[:tr[1]].mean()) < 1e-3 and abs(z[:tr[1]].std(0).mean() - 1) < 1e-2
L, H = 96, 24
dtr, dva, dte = (WindowDataset(z, *s, L, H, c) for s, c in ((tr, False), (va, True), (te, True)))
print("windows:", len(dtr), len(dva), len(dte))
xb = torch.stack([dtr[i][0] for i in range(8)]); yb = torch.stack([dtr[i][1] for i in range(8)])
assert xb.shape == (8, L, 6) and yb.shape == (8, H, 6)
# leakage: last target index of train windows must be < start of val; val windows' targets lie inside val
assert dtr.lo + len(dtr) - 1 + L + H <= tr[1]
assert dva.lo + L >= va[0] and dte.lo + L >= te[0]
torch.manual_seed(0)
m = Forecaster(6, L, H)
print("params:", count_params(m))
out = m(xb); assert out.shape == yb.shape, out.shape
loss = torch.nn.functional.mse_loss(out, yb); loss.backward()
assert torch.isfinite(loss)
missing = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
assert not missing, missing
print(f"forward ok {tuple(out.shape)}, loss={loss.item():.4f}, all {sum(1 for _ in m.parameters())} params have finite grads")
opt = torch.optim.AdamW(m.parameters(), 3e-3); m.eval()
first = None
for i in range(60):
    opt.zero_grad(); l = torch.nn.functional.mse_loss(m(xb), yb); l.backward(); opt.step()
    first = first or l.item()
print(f"overfit one batch: {first:.4f} -> {l.item():.4f}")
assert l.item() < first * 0.5
print("ALL TESTS PASSED")
