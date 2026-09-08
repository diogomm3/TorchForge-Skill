"""Pre-flight check: run this BEFORE any real training.

Usage:
    python smoke_test.py                      # single process checks 1-8
    python smoke_test.py --dist-check         # plus 2-process gloo/CPU check
    python smoke_test.py --strategy fsdp --dist-check
    python smoke_test.py --model_args '{"depth": 2}'   # same flags as train.py
    python smoke_test.py --bs 8 --steps 300 --drop 0.5 # test-only options

Checks (PASS/FAIL per check; exit code 1 if any fails; JSON report written to
`smoke_report.json`):

1. The model builds and its parameters are finite.
2. A batch loads and its keys match `model.forward`.
3. FORWARD: returns a dict with a scalar, finite `loss` that requires grad.
4. BACKWARD: every trainable parameter gets a finite gradient (parameters
   without one are listed: they decide whether `find_unused_parameters` is
   needed) and the total gradient norm is positive.
5. OVERFIT ONE BATCH: AdamW on a single batch (at most `--steps`, early exit)
   must cut the loss below `--drop` of its initial value. This catches wrong
   labels, detached graphs, broken masks and bad learning rates.
6. ATTENTION FLAG: for models containing `attention.Attention`, the flash and
   reference implementations produce the same loss.
7. SAMPLE HOOKS: `data.log_samples` and `data.generate_samples` (when defined)
   run on a real batch and return dicts. Generation loops that outgrow the
   model's context window fail here instead of mid-training.
8. MIXED PRECISION: forward/backward under the configured autocast dtype
   stays finite.
9. (`--dist-check`) Two processes: the strategy's wrapper works, and the
   parameters stay identical across ranks after optimizer steps.

On CUDA the flash kernels need fp16/bf16, so checks 3-6 run under autocast with
the configured precision there. On CPU they run in fp32.
"""

import contextlib
import json
import os
import socket
import sys
import tempfile
import traceback
from typing import Any, Callable, Optional

import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils import data as torch_data

import attention
import config
import data as data_mod
import dist_utils
import model as model_mod

_REPORT: list[dict[str, Any]] = []


def check(name: str, function: Callable[[], Any]) -> bool:
    """Runs one check, prints PASS/FAIL and records it in the report.

    Args:
        name: Human-readable check name.
        function: Zero-argument callable; raises on failure, may return a
            detail value that is printed.

    Returns:
        True if the check passed.
    """
    try:
        detail = function()
        _REPORT.append({"check": name, "ok": True, "detail": detail})
        print(f"PASS  {name}" + (f"  -> {detail}" if detail else ""))
        return True
    except Exception as error:  # pylint: disable=broad-except
        message = f"{type(error).__name__}: {error}"
        _REPORT.append({"check": name, "ok": False, "detail": message})
        print(f"FAIL  {name}  -> {message}")
        if os.environ.get("SMOKE_VERBOSE"):
            traceback.print_exc()
        return False


def get_batch(cfg: config.Config, size: int) -> dict[str, Any]:
    """Collates the first `size` training items into a batch.

    Args:
        cfg: Project configuration.
        size: Number of items.

    Returns:
        The collated CPU batch dict.
    """
    train_ds, _ = data_mod.build_datasets(cfg)
    items = [train_ds[i] for i in range(min(size, len(train_ds)))]
    collate = (getattr(data_mod, "collate_fn", None)
               or torch_data.default_collate)
    return collate(items)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Moves tensors of a batch to a device.

    Args:
        batch: Batch dict.
        device: Target device.

    Returns:
        A new dict with tensors on `device`.
    """
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def autocast_for(cfg: config.Config, device: torch.device) -> Any:
    """Returns the autocast context used by checks 3-6.

    Args:
        cfg: Project configuration (`precision`).
        device: Device the checks run on.

    Returns:
        bf16 autocast on CUDA (fp16 is replaced by bf16 because no grad
        scaler is used here), a no-op context on CPU.
    """
    if device.type != "cuda" or cfg.precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def run_single_process_checks(
    cfg: config.Config, batch_size: int, max_steps: int, drop: float
) -> None:
    """Runs checks 1-8 in this process.

    Args:
        cfg: Project configuration.
        batch_size: Batch size used by the checks.
        max_steps: Step budget of the overfit check.
        drop: Required final/initial loss ratio of the overfit check.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_utils.seed_everything(cfg.seed)
    ctx: dict[str, Any] = {}

    def build() -> str:
        """Check 1: builds the model and tests the initial parameters."""
        model = model_mod.build_model(cfg).to(device)
        ctx["model"] = model
        count = sum(p.numel() for p in model.parameters())
        bad = [n for n, p in model.named_parameters()
               if not torch.isfinite(p).all()]
        assert not bad, f"non-finite params at init: {bad[:5]}"
        return f"{count / 1e6:.3f}M params"

    if not check("1. model builds, params finite", build):
        return

    def load() -> dict[str, str]:
        """Check 2: loads one batch."""
        batch = get_batch(cfg, batch_size)
        ctx["batch"] = to_device(batch, device)
        return {k: f"{tuple(v.shape)} {v.dtype}" for k, v in batch.items()
                if torch.is_tensor(v)}

    if not check("2. data: batch loads", load):
        return
    model, batch = ctx["model"], ctx["batch"]
    model.train()

    def forward() -> str:
        """Check 3: one forward pass."""
        with autocast_for(cfg, device):
            out = model(**batch)
        assert isinstance(out, dict) and "loss" in out, (
            "forward must return a dict with 'loss'")
        loss = out["loss"]
        assert loss.ndim == 0, f"loss must be scalar, got {tuple(loss.shape)}"
        assert torch.isfinite(loss), f"loss is {loss.item()}"
        assert loss.requires_grad, (
            "loss has no grad_fn (detached graph? no_grad? .item() inside "
            "forward?)")
        return f"loss={loss.item():.4f}"

    if not check("3. forward pass", forward):
        return

    def backward() -> str:
        """Check 4: backward pass reaches every parameter."""
        model.zero_grad(set_to_none=True)
        with autocast_for(cfg, device):
            loss = model(**batch)["loss"]
        loss.backward()
        missing = [n for n, p in model.named_parameters()
                   if p.requires_grad and p.grad is None]
        nonfinite = [n for n, p in model.named_parameters()
                     if p.grad is not None and not torch.isfinite(p.grad).all()]
        total = torch.sqrt(sum(p.grad.float().pow(2).sum()
                               for p in model.parameters()
                               if p.grad is not None))
        assert not nonfinite, f"non-finite grads: {nonfinite[:5]}"
        assert total > 0, "total gradient norm is 0"
        if missing:
            raise AssertionError(
                f"{len(missing)} params got NO gradient (unused/detached): "
                f"{missing[:6]} -> remove them, or set "
                "find_unused_parameters=true for DDP")
        return f"grad_norm={total.item():.4f}"

    check("4. backward pass (all params get finite grads)", backward)

    def overfit() -> str:
        """Check 5: the loss on a single batch must collapse."""
        fresh = model_mod.build_model(cfg).to(device)
        fresh.train()
        for module in fresh.modules():  # Dropout off: determinism.
            if isinstance(module, nn.modules.dropout._DropoutNd):
                module.p = 0.0
        optimizer = torch.optim.AdamW(
            fresh.parameters(), lr=3e-3, weight_decay=0.0)
        first, step = None, 0
        for step in range(max_steps):
            optimizer.zero_grad(set_to_none=True)
            with autocast_for(cfg, device):
                loss = fresh(**batch)["loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(fresh.parameters(), 1.0)
            optimizer.step()
            first = loss.item() if first is None else first
            # Stop early once comfortably below the threshold (>= 10 steps).
            if step >= 9 and loss.item() < first * drop * 0.5:
                break
        last = loss.item()
        assert last < first * drop, (
            f"loss {first:.4f} -> {last:.4f} after {step + 1} steps on ONE "
            f"batch; expected < {drop:.0%} of initial. Check labels, loss, "
            "masking and lr (raise --steps only after ruling those out).")
        return f"loss {first:.4f} -> {last:.4f} in {step + 1} steps"

    check(f"5. overfit one batch (<= {max_steps} steps)", overfit)

    def flash_equivalence() -> str:
        """Check 6: flash and reference attention agree inside the model."""
        layers = [m for m in model.modules()
                  if isinstance(m, attention.Attention)]
        if not layers:
            return "no attention.Attention layers; skipped"
        was_training = model.training
        model.eval()
        original = [layer.use_flash for layer in layers]
        outputs: dict[bool, list[torch.Tensor]] = {}
        try:
            for flag in (True, False):
                outputs[flag] = []
                handles = [layer.register_forward_hook(
                    lambda _m, _i, out, flag=flag: outputs[flag].append(
                        out.detach().float().cpu())) for layer in layers]
                for layer in layers:
                    layer.use_flash = flag
                with torch.no_grad(), autocast_for(cfg, device):
                    model(**batch)
                for handle in handles:
                    handle.remove()
        finally:
            for layer, flag in zip(layers, original):
                layer.use_flash = flag
            model.train(was_training)
        # Compare the attention outputs themselves (not just the loss), so a
        # flag that silently did nothing cannot pass.
        diff = max((a - b).abs().max().item()
                   for a, b in zip(outputs[True], outputs[False]))
        tolerance = 1e-4 if device.type == "cpu" else 5e-2
        assert len(outputs[True]) == len(outputs[False]) == len(layers), (
            "attention layers did not all run in both modes")
        assert diff < tolerance, (
            f"flash vs reference attention outputs differ by {diff:.2e}")
        return (f"{len(layers)} attention layers, max |diff|={diff:.2e} "
                f"(tolerance {tolerance:.0e})")

    check("6. attention: flash == reference", flash_equivalence)

    def sample_hooks() -> str:
        """Check 7: the W&B sample hooks run on a real batch."""
        ran = []
        model.eval()
        with torch.no_grad(), autocast_for(cfg, device):
            outputs = model(**batch)
        cpu_batch = {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
        cpu_out = {k: v.detach().float().cpu() for k, v in outputs.items()
                   if torch.is_tensor(v)}
        if hasattr(data_mod, "log_samples"):
            for out in (None, cpu_out):  # step 0 has no predictions yet
                result = data_mod.log_samples(cpu_batch, out, cfg.num_samples)
                assert isinstance(result, dict), "log_samples must return dict"
            ran.append("log_samples")
        if hasattr(data_mod, "generate_samples"):
            with torch.no_grad(), autocast_for(cfg, device):
                result = data_mod.generate_samples(
                    model, cpu_batch, cfg.num_samples, device)
            assert isinstance(result, dict), (
                "generate_samples must return a dict of W&B media")
            ran.append("generate_samples")
        model.train()
        return ", ".join(ran) + " ok" if ran else "no sample hooks defined"

    check("7. sample hooks run (log_samples / generate_samples)", sample_hooks)

    def mixed_precision() -> str:
        """Check 8: forward/backward under the configured precision."""
        dtype = dist_utils.amp_dtype(cfg.precision)
        if dtype is None:
            return "precision=fp32, skipped"
        if device.type == "cpu" and dtype == torch.float16:
            return "fp16 on CPU, skipped"
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype):
            loss = model(**batch)["loss"]
        assert torch.isfinite(loss), f"non-finite loss under {cfg.precision}"
        loss.float().backward()
        bad = [n for n, p in model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"non-finite grads under {cfg.precision}: {bad[:5]}"
        return f"{cfg.precision} ok, loss={loss.item():.4f}"

    check("8. mixed precision forward/backward", mixed_precision)


def _dist_worker(
    rank: int, world_size: int, cfg_dict: dict[str, Any], port: int,
    result_dir: str,
) -> None:
    """Runs the distributed check in one spawned process.

    Args:
        rank: Rank of this process.
        world_size: Number of processes.
        cfg_dict: Configuration as a dict (picklable).
        port: Free TCP port for the rendezvous.
        result_dir: Directory where each rank writes `r<rank>.txt`.
    """
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank),
                      WORLD_SIZE=str(world_size), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    cfg = config.Config(**cfg_dict)
    cfg.precision = "fp32"  # Exact comparisons across ranks.
    device = torch.device("cpu")
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    info = dist_utils.DistInfo(rank, rank, world_size, device, "gloo")
    error: Optional[str] = None
    try:
        dist_utils.seed_everything(cfg.seed)
        model = dist_utils.wrap_model(model_mod.build_model(cfg), cfg, info)
        full = get_batch(cfg, 2 * world_size)
        mine = {k: (v[rank::world_size] if torch.is_tensor(v) else v)
                for k, v in full.items()}
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(2):
            optimizer.zero_grad()
            out = model(**mine)
            out["loss"].backward()
            optimizer.step()
        # Parameters must match across ranks (DTensor shards are compared
        # through `full_tensor`).
        diffs = []
        for _, param in model.named_parameters():
            value = (param.full_tensor() if hasattr(param, "full_tensor")
                     else param.detach())
            reference = value.clone()
            dist.broadcast(reference, src=0)
            diffs.append((value - reference).abs().max().item())
        assert max(diffs) < 1e-5, (
            f"parameters diverged across ranks (max diff {max(diffs):.2e})")
        assert torch.isfinite(out["loss"]), "non-finite loss"
    except Exception as exc:  # pylint: disable=broad-except
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        with open(os.path.join(result_dir, f"r{rank}.txt"), "w") as handle:
            handle.write(error or "ok")
        try:
            dist.destroy_process_group()
        except Exception:  # pylint: disable=broad-except
            pass  # Teardown problems must not hide the real result.


def run_dist_check(cfg: config.Config, world_size: int = 2) -> None:
    """Check 9: spawns `world_size` CPU processes and verifies wrapping.

    Args:
        cfg: Project configuration (`strategy` decides DDP vs FSDP2).
        world_size: Number of processes to spawn.
    """

    def run() -> str:
        """Spawns the workers and collects their verdicts."""
        with tempfile.TemporaryDirectory() as directory:
            sock = socket.socket()
            sock.bind(("", 0))
            port = sock.getsockname()[1]
            sock.close()
            mp.spawn(_dist_worker,
                     args=(world_size, cfg.to_dict(), port, directory),
                     nprocs=world_size, join=True)
            results = []
            for rank in range(world_size):
                with open(os.path.join(directory, f"r{rank}.txt")) as handle:
                    results.append(handle.read())
        failed = [r for r in results if r != "ok"]
        assert not failed, "; ".join(failed)
        return (f"{world_size} procs, gloo/cpu, strategy={cfg.strategy}: "
                "wrap + fwd/bwd + 2 SGD steps, params in sync")

    check(f"9. distributed ({cfg.strategy}) {world_size}-process check", run)


def main() -> None:
    """Parses flags, runs the checks, writes the report, sets the exit code."""
    flags = {"--dist-check": False}
    options: dict[str, Any] = {"--bs": 8, "--steps": 300, "--drop": 0.5}
    rest, args = [], iter(sys.argv[1:])
    for arg in args:
        if arg in flags:
            flags[arg] = True
        elif arg in options:
            options[arg] = type(options[arg])(next(args))
        else:
            rest.append(arg)
    cfg = config.parse_config(rest)
    run_single_process_checks(
        cfg, options["--bs"], options["--steps"], options["--drop"])
    if flags["--dist-check"]:
        run_dist_check(cfg)
    with open("smoke_report.json", "w") as handle:
        json.dump(_REPORT, handle, indent=2)
    failed = [r for r in _REPORT if not r["ok"]]
    print(f"\n{len(_REPORT) - len(failed)}/{len(_REPORT)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
