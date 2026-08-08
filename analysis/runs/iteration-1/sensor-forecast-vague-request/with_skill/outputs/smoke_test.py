"""Pre-flight check: run this BEFORE any real training.

    python smoke_test.py                       # single process: forward, backward, overfit, amp
    python smoke_test.py --dist-check          # + 2-process CPU/gloo DDP (or FSDP2) check
    python smoke_test.py --strategy fsdp --dist-check
    python smoke_test.py --model_args '{"depth": 2}' --data_args '{}'   # same flags as train.py

Checks (each prints PASS/FAIL, exit code != 0 if any fail; JSON report in smoke_report.json):
  1. model builds, params are finite, parameter count printed
  2. data: a batch loads, keys match model.forward, shapes/dtypes printed
  3. FORWARD: returns a dict with a scalar finite "loss" that requires grad
  4. BACKWARD: every trainable parameter received a gradient (reports the ones that did not
     => tells you whether find_unused_parameters is needed), all grads finite, grad-norm > 0
  5. OVERFIT-ONE-BATCH: 40 AdamW steps on a single batch must cut the loss substantially.
     This is the single most valuable test: it catches wrong labels, detached graphs,
     broken loss masks, lr bugs.
  6. mixed precision: forward/backward under the configured autocast dtype stays finite
  7. (--dist-check) 2 processes: DDP/FSDP wrap works, gradients are identical across ranks,
     weights stay in sync after an optimizer step.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import data as data_mod
import model as model_mod
from config import parse_config
from dist_utils import DistInfo, amp_dtype, seed_everything, wrap_model

REPORT: list[dict] = []


def check(name, fn):
    try:
        detail = fn()
        REPORT.append({"check": name, "ok": True, "detail": detail})
        print(f"PASS  {name}" + (f"  -> {detail}" if detail else ""))
        return True
    except Exception as e:
        REPORT.append({"check": name, "ok": False, "detail": f"{type(e).__name__}: {e}"})
        print(f"FAIL  {name}  -> {type(e).__name__}: {e}")
        if os.environ.get("SMOKE_VERBOSE"):
            traceback.print_exc()
        return False


def get_batch(cfg, n):
    train_ds, _ = data_mod.build_datasets(cfg)
    items = [train_ds[i] for i in range(min(n, len(train_ds)))]
    collate = getattr(data_mod, "collate_fn", None) or torch.utils.data.default_collate
    return collate(items)


def to_dev(batch, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def single_process(cfg, bs, steps, drop):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)
    ctx = {}

    def c_model():
        m = model_mod.build_model(cfg).to(dev)
        ctx["m"] = m
        n = sum(p.numel() for p in m.parameters())
        bad = [k for k, p in m.named_parameters() if not torch.isfinite(p).all()]
        assert not bad, f"non-finite params at init: {bad[:5]}"
        return f"{n / 1e6:.3f}M params"
    ok = check("1. model builds, params finite", c_model)
    if not ok:
        return

    def c_data():
        b = get_batch(cfg, bs)
        ctx["b"] = to_dev(b, dev)
        return {k: f"{tuple(v.shape)} {v.dtype}" for k, v in b.items() if torch.is_tensor(v)}
    if not check("2. data: batch loads", c_data):
        return
    m, b = ctx["m"], ctx["b"]
    m.train()

    def c_fwd():
        out = m(**b)
        assert isinstance(out, dict) and "loss" in out, "forward must return a dict with 'loss'"
        loss = out["loss"]
        assert loss.ndim == 0, f"loss must be a scalar, got shape {tuple(loss.shape)}"
        assert torch.isfinite(loss), f"loss is {loss.item()}"
        assert loss.requires_grad, "loss has no grad_fn (graph detached? no_grad? .item() inside forward?)"
        ctx["loss0"] = loss.item()
        return f"loss={loss.item():.4f}"
    if not check("3. forward pass", c_fwd):
        return

    def c_bwd():
        m.zero_grad(set_to_none=True)
        m(**b)["loss"].backward()
        none = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        nonfin = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        total = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in m.parameters() if p.grad is not None))
        assert not nonfin, f"non-finite grads: {nonfin[:5]}"
        assert total > 0, "total grad norm is 0"
        msg = f"grad_norm={total.item():.4f}"
        if none:
            raise AssertionError(f"{len(none)} params got NO gradient (unused / detached): {none[:6]} "
                                 f"-> remove them, or set find_unused_parameters=true for DDP")
        return msg
    check("4. backward pass (all params get finite grads)", c_bwd)

    def c_overfit():
        mm = model_mod.build_model(cfg).to(dev)
        mm.train()
        for mod in mm.modules():  # dropout off: we want determinism for this test
            if isinstance(mod, torch.nn.modules.dropout._DropoutNd):
                mod.p = 0.0
        opt = torch.optim.AdamW(mm.parameters(), lr=3e-3, weight_decay=0.0)
        first = None
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = mm(**b)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
            opt.step()
            first = loss.item() if first is None else first
        last = loss.item()
        assert last < first * drop, (f"loss {first:.4f} -> {last:.4f} after {steps} steps on ONE batch; "
                                      f"expected < {drop:.0%} of initial. Check labels/loss/masking/lr.")
        return f"loss {first:.4f} -> {last:.4f}"
    check(f"5. overfit one batch ({steps} steps)", c_overfit)

    def c_amp():
        dt = amp_dtype(cfg.precision)
        if dt is None:
            return "precision=fp32, skipped"
        if dev.type == "cpu" and dt == torch.float16:
            return "fp16 on CPU, skipped"
        m.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=dt):
            loss = m(**b)["loss"]
        assert torch.isfinite(loss), f"loss non-finite under {cfg.precision}"
        loss.float().backward()
        bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"non-finite grads under {cfg.precision}: {bad[:5]}"
        return f"{cfg.precision} ok, loss={loss.item():.4f}"
    check("6. mixed precision forward/backward", c_amp)


# --------------------------------------------------------------- distributed
def _dist_worker(rank, world, cfg_dict, port, result_dir):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    from config import Config
    cfg = Config(**cfg_dict)
    cfg.precision = "fp32"  # exact comparisons
    dev = torch.device("cpu")
    dist.init_process_group("gloo", rank=rank, world_size=world)
    info = DistInfo(rank, rank, world, dev, "gloo")
    err = None
    try:
        seed_everything(cfg.seed)
        model = wrap_model(model_mod.build_model(cfg), cfg, info)
        full = get_batch(cfg, 2 * world)
        mine = {k: (v[rank::world] if torch.is_tensor(v) else v) for k, v in full.items()}
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(2):
            opt.zero_grad()
            out = model(**mine)
            out["loss"].backward()
            opt.step()
        # gradients/params must match across ranks (DTensor shards are compared via full_tensor)
        diffs = []
        for n, p in model.named_parameters():
            t = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()
            ref = t.clone()
            dist.broadcast(ref, src=0)
            diffs.append((t - ref).abs().max().item())
        assert max(diffs) < 1e-5, f"parameters diverged across ranks (max diff {max(diffs):.2e})"
        assert torch.isfinite(out["loss"]), "non-finite loss"
        # unused-parameter detection under DDP would have raised during backward already
    except Exception as e:
        err = f"rank {rank}: {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        with open(os.path.join(result_dir, f"r{rank}.txt"), "w") as f:
            f.write(err or "ok")
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def dist_check(cfg, world=2):
    def run():
        with tempfile.TemporaryDirectory() as d:
            import socket
            s = socket.socket()
            s.bind(("", 0))
            port = s.getsockname()[1]
            s.close()
            mp.spawn(_dist_worker, args=(world, cfg.to_dict(), port, d), nprocs=world, join=True)
            res = [open(os.path.join(d, f"r{r}.txt")).read() for r in range(world)]
        bad = [r for r in res if r != "ok"]
        assert not bad, "; ".join(bad)
        return f"{world} procs, gloo/cpu, strategy={cfg.strategy}: wrap + fwd/bwd + 2 SGD steps, params in sync"
    check(f"7. distributed ({cfg.strategy}) {world}-process check", run)


def main():
    argv = sys.argv[1:]
    flags = {"--dist-check": False}
    extra = {"--bs": 8, "--steps": 40, "--drop": 0.5}
    rest = []
    it = iter(argv)
    for a in it:
        if a in flags:
            flags[a] = True
        elif a in extra:
            extra[a] = type(extra[a])(next(it))
        else:
            rest.append(a)
    cfg = parse_config(rest)
    single_process(cfg, extra["--bs"], extra["--steps"], extra["--drop"])
    if flags["--dist-check"]:
        dist_check(cfg)
    with open("smoke_report.json", "w") as f:
        json.dump(REPORT, f, indent=2)
    failed = [r for r in REPORT if not r["ok"]]
    print(f"\n{len(REPORT) - len(failed)}/{len(REPORT)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
