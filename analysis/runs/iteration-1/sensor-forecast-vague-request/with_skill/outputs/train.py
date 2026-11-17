"""Distributed training loop (DDP or FSDP2) with full W&B logging, DCP checkpointing and resume.

Run:  torchrun --standalone --nproc_per_node=N train.py --max_steps 2000 ...
      python train.py ...                       (single process, CPU or 1 GPU)
Model/data are plugged in through model.py / data.py (see their docstrings).
"""
from __future__ import annotations

import glob
import itertools
import math
import os
import shutil
import signal
import sys
import time
import traceback

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict, get_state_dict,
                                                      set_state_dict)
from torch.utils.data import DataLoader, DistributedSampler

import data as data_mod
import model as model_mod
from config import parse_config
from dist_utils import (all_reduce_sum, amp_dtype, barrier, broadcast_object, cleanup, seed_everything,
                        setup_distributed, wrap_model)
from wandb_logging import WandbLogger

_STOP = {"flag": False}


def _on_sigterm(*_):
    _STOP["flag"] = True  # checked at log boundaries; lets us checkpoint before pre-emption


# --------------------------------------------------------------------- helpers
def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def to_cpu(x):
    if torch.is_tensor(x):
        return x.detach().float().cpu() if x.is_floating_point() else x.detach().cpu()
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    return x


def batch_size_of(batch) -> int:
    for v in batch.values():
        if torch.is_tensor(v):
            return v.shape[0]
    return 1


def build_optimizer(model, cfg, device):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or n.endswith(".bias") else decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    kw = dict(lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    if device.type == "cuda":
        kw["fused"] = True
    return torch.optim.AdamW(groups, **kw)


def build_scheduler(opt, cfg):
    def f(step):
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        if cfg.schedule == "constant":
            return 1.0
        t = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
        if cfg.schedule == "linear":
            return 1.0 - (1.0 - cfg.min_lr_ratio) * t
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def make_loader(ds, cfg, info, train: bool):
    sampler = DistributedSampler(ds, num_replicas=info.world_size, rank=info.rank, shuffle=train,
                                 seed=cfg.seed, drop_last=train)
    nw = cfg.num_workers
    kw = dict(num_workers=nw, pin_memory=info.device.type == "cuda", drop_last=train,
              collate_fn=getattr(data_mod, "collate_fn", None))
    if nw > 0:
        kw.update(persistent_workers=True, prefetch_factor=cfg.prefetch_factor)
    return DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, **kw), sampler


def batches_forever(loader, sampler, start_micro: int):
    """Yields (epoch, batch) across epochs. On resume, fast-forwards inside the epoch."""
    n = len(loader)
    epoch, skip = divmod(start_micro, n)
    while True:
        sampler.set_epoch(epoch)
        it = iter(loader)
        if skip:
            it = itertools.islice(it, skip, None)
            skip = 0
        for b in it:
            yield epoch, b
        epoch += 1


@torch.no_grad()
def evaluate(model, loader, cfg, info, autocast_ctx):
    model.eval()
    sums, n_total, first = {}, torch.zeros((), device=info.device), None
    for i, batch in enumerate(loader):
        if cfg.eval_batches and i >= cfg.eval_batches:
            break
        b = to_device(batch, info.device)
        with autocast_ctx():
            out = model(**b)
        n = float(batch_size_of(batch))
        vals = {"loss": out["loss"], **out.get("metrics", {})}
        for k, v in vals.items():
            sums[k] = sums.get(k, torch.zeros((), device=info.device)) + v.detach().float() * n
        n_total += n
        if first is None and info.is_main:
            first = (to_cpu(batch), to_cpu({k: v for k, v in out.items() if torch.is_tensor(v)}))
    keys = sorted(sums)
    packed = torch.stack([sums[k] for k in keys] + [n_total]) if keys else n_total.view(1)
    all_reduce_sum(packed)
    model.train()
    metrics = {k: (packed[i] / packed[-1]).item() for i, k in enumerate(keys)}
    return metrics, first


# --------------------------------------------------------------- checkpointing
def ckpt_root(cfg):
    return os.path.join(cfg.out_dir, cfg.run_name, "checkpoints")


def find_latest(cfg):
    done = sorted(glob.glob(os.path.join(ckpt_root(cfg), "step_*", "COMPLETE")))
    return os.path.dirname(done[-1]) if done else None


def save_checkpoint(model, opt, sched, scaler, step, micro, best, cfg, info, tag=None):
    path = os.path.join(ckpt_root(cfg), tag or f"step_{step:09d}")
    model_sd, opt_sd = get_state_dict(model, opt)  # handles DDP and FSDP2, unified format
    dcp.save({"model": model_sd, "optim": opt_sd}, checkpoint_id=path)
    if info.is_main:
        torch.save({"step": step, "micro": micro, "best": best, "sched": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler else None, "cfg": cfg.to_dict()},
                   os.path.join(path, "trainer_state.pt"))
        open(os.path.join(path, "COMPLETE"), "w").close()  # written last => crash-safe
        if tag is None:
            old = sorted(glob.glob(os.path.join(ckpt_root(cfg), "step_*")))[:-cfg.keep_last]
            for d in old:
                shutil.rmtree(d, ignore_errors=True)
    barrier()
    return path


def load_checkpoint(path, model, opt, sched, scaler):
    model_sd, opt_sd = get_state_dict(model, opt)
    state = {"model": model_sd, "optim": opt_sd}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    ts = torch.load(os.path.join(path, "trainer_state.pt"), map_location="cpu", weights_only=False)
    sched.load_state_dict(ts["sched"])
    if scaler and ts["scaler"]:
        scaler.load_state_dict(ts["scaler"])
    return ts["step"], ts["micro"], ts["best"]


def export_final(model, cfg, info):
    """Consolidated single-file weights (all ranks must call; rank 0 writes)."""
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    path = os.path.join(cfg.out_dir, cfg.run_name, "final_model.pt")
    if info.is_main:
        torch.save(sd, path)
    barrier()
    return path


# ------------------------------------------------------------------------ main
def main(argv=None):
    cfg = parse_config(argv)
    info = setup_distributed()
    signal.signal(signal.SIGTERM, _on_sigterm)
    seed_everything(cfg.seed)                       # identical init on every rank
    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # ---- resume bookkeeping (decide BEFORE wandb.init so the run id is reused) ----
    resume_path = None
    if cfg.resume == "auto":
        resume_path = find_latest(cfg)
    elif cfg.resume != "none":
        resume_path = cfg.resume
    id_file = os.path.join(run_dir, "wandb_run_id.txt")
    run_id = open(id_file).read().strip() if (resume_path and os.path.exists(id_file)) else None

    logger = WandbLogger(cfg, info, run_dir, resume_id=run_id)
    if info.is_main and logger.run_id:
        open(id_file, "w").write(logger.run_id)

    try:
        # ---- data ----
        train_ds, val_ds = data_mod.build_datasets(cfg)
        train_loader, train_sampler = make_loader(train_ds, cfg, info, train=True)
        val_loader, _ = make_loader(val_ds, cfg, info, train=False)
        if hasattr(data_mod, "dataset_summary"):
            logger.log_dataset_summary(data_mod.dataset_summary(train_ds, val_ds))

        # ---- model ----
        raw = model_mod.build_model(cfg)
        flops = None
        try:  # forward FLOPs for one sample, rank 0 only, before wrapping
            if info.is_main:
                from torch.utils.flop_counter import FlopCounterMode
                probe = {k: v[:1] for k, v in next(iter(train_loader)).items() if torch.is_tensor(v)}
                with FlopCounterMode(display=False) as fc, torch.no_grad():
                    raw(**probe)
                flops = fc.get_total_flops()
        except Exception:
            pass
        logger.log_model_overview(raw, flops)
        if cfg.precision == "fp16" and info.device.type == "cpu":
            cfg.precision = "bf16"  # fp16 autocast is not useful on CPU
        model = wrap_model(raw, cfg, info)          # `model` is the module used for state dicts
        fwd = torch.compile(model) if cfg.compile else model
        logger.watch(model.module if hasattr(model, "module") else model)
        logger.attach_activation_hooks(raw)

        # ---- optimisation ----
        opt = build_optimizer(model, cfg, info.device)
        sched = build_scheduler(opt, cfg)
        use_scaler = cfg.precision == "fp16" and info.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        dt = amp_dtype(cfg.precision)
        fsdp = cfg.strategy == "fsdp"

        def autocast_ctx():
            # FSDP2 casts params itself via MixedPrecisionPolicy; DDP/single use autocast
            if dt is None or fsdp:
                return torch.autocast(info.device.type, enabled=False)
            return torch.autocast(info.device.type, dtype=dt)

        step, micro, best = 0, 0, float("inf")
        if resume_path:
            step, micro, best = load_checkpoint(resume_path, model, opt, sched, scaler)
            if info.is_main:
                print(f"[resume] {resume_path} @ step {step}")

        steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
        gen = batches_forever(train_loader, train_sampler, micro)
        model.train()
        if info.is_main:
            print(f"world={info.world_size} device={info.device} strategy={cfg.strategy} "
                  f"global_batch={cfg.batch_size * cfg.grad_accum * info.world_size} steps={cfg.max_steps}")

        # step-0 sanity logs: what the model actually sees
        if step == 0 and info.is_main and hasattr(data_mod, "log_samples"):
            first = to_cpu(next(iter(train_loader)))
            logger.log_train_samples(0, data_mod.log_samples(first, None, cfg.num_samples))

        run_loss: dict[str, torch.Tensor] = {}
        n_bad, t_end = 0, time.perf_counter()
        last_eval: dict = {}
        while step < cfg.max_steps:
            t0 = time.perf_counter()
            hist_step = (step % cfg.hist_every == 0) and logger.level >= 2
            log_step = step % cfg.log_every == 0
            if hist_step:
                logger.capture(True)
            data_time = 0.0
            for m in range(cfg.grad_accum):
                td = time.perf_counter()
                epoch, batch = next(gen)
                batch = to_device(batch, info.device)
                data_time += time.perf_counter() - td
                last = m == cfg.grad_accum - 1
                # skip gradient all-reduce on non-final micro-steps
                if cfg.grad_accum > 1 and not last:
                    if fsdp:
                        model.set_requires_gradient_sync(False)
                        sync_ctx = torch.autocast(info.device.type, enabled=False)
                    elif info.distributed:
                        sync_ctx = model.no_sync()
                    else:
                        sync_ctx = torch.autocast(info.device.type, enabled=False)
                else:
                    if fsdp:
                        model.set_requires_gradient_sync(True)
                    sync_ctx = torch.autocast(info.device.type, enabled=False)
                with sync_ctx:
                    with autocast_ctx():
                        out = fwd(**batch)
                        loss = out["loss"] / cfg.grad_accum
                    (scaler.scale(loss) if scaler else loss).backward()
                micro += 1
                for k, v in {"loss": out["loss"], **out.get("metrics", {})}.items():
                    run_loss[k] = run_loss.get(k, 0) + v.detach().float() / cfg.grad_accum
                if hist_step and m == 0:
                    logger.log_activations(step)  # activations captured during this forward

            if scaler:
                scaler.unscale_(opt)
            lr_now = sched.get_last_lr()[0]
            if hist_step or (log_step and logger.level >= 2):
                logger.param_stats(model, lr_now, step, histograms=hist_step)  # all ranks (collective for FSDP)
            gn = None
            if cfg.grad_clip:
                gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                gn_t = gn_t.full_tensor() if hasattr(gn_t, "full_tensor") else gn_t
                finite = bool(torch.isfinite(gn_t))
                gn = float(gn_t) if log_step else None
            else:
                finite = bool(torch.isfinite(loss.detach()))
            if finite:
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                n_bad = 0
            else:  # skip the update instead of poisoning the weights
                n_bad += 1
                if scaler:
                    scaler.update()
                logger.alert("non-finite gradient", f"step {step}: skipped update ({n_bad} in a row)")
                if n_bad >= 10:
                    raise RuntimeError("10 consecutive non-finite steps; aborting")
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1

            if (step - 1) % cfg.log_every == 0 or step == cfg.max_steps:
                if info.device.type == "cuda":
                    torch.cuda.synchronize()
                st = time.perf_counter() - t0
                means = {k: float(v) for k, v in run_loss.items()}
                run_loss = {}
                logger.rank_timing(st, step)
                logger.log_train(step, means, [g["lr"] for g in opt.param_groups],
                                 cfg.batch_size * cfg.grad_accum * info.world_size / st, data_time, st, gn,
                                 scaler.get_scale() if scaler else None, step / steps_per_epoch)
                if info.is_main and step % (cfg.log_every * 10) == 0:
                    print(f"step {step}/{cfg.max_steps} loss {means['loss']:.4f} lr {lr_now:.2e} {st * 1000:.0f}ms")
                flag = torch.tensor([float(_STOP["flag"])], device=info.device)
                if info.distributed:
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                if flag.item() > 0:
                    save_checkpoint(model, opt, sched, scaler, step, micro, best, cfg, info)
                    logger.alert("preempted", f"checkpoint saved at step {step}")
                    print("[sigterm] checkpointed, exiting")
                    logger.finish(0)
                    cleanup()
                    return

            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                last_eval, first = evaluate(fwd, val_loader, cfg, info, autocast_ctx)
                samples = None
                if first is not None and hasattr(data_mod, "log_samples"):
                    samples = data_mod.log_samples(first[0], first[1], cfg.num_samples)
                logger.log_eval(step, last_eval, samples)
                if info.is_main:
                    print(f"[eval] step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in last_eval.items()))
                if last_eval["loss"] < best:
                    best = last_eval["loss"]
                    logger.summary({"best/val_loss": best, "best/step": step})
            elif logger.level >= 2 and step % cfg.sample_every == 0 and hasattr(data_mod, "log_samples"):
                # EVERY rank must run this forward: under FSDP a forward is a collective, and a
                # rank-0-only forward deadlocks. Only rank 0 builds/logs the media.
                model.eval()
                with torch.no_grad(), autocast_ctx():
                    pb = {k: v[:cfg.num_samples] for k, v in batch.items() if torch.is_tensor(v)}
                    o = fwd(**pb)
                model.train()
                if info.is_main:
                    logger.log_train_samples(step, data_mod.log_samples(
                        to_cpu(pb), to_cpu({k: v for k, v in o.items() if torch.is_tensor(v)}), cfg.num_samples))

            if step % cfg.save_every == 0 or step == cfg.max_steps:
                path = save_checkpoint(model, opt, sched, scaler, step, micro, best, cfg, info)
                if info.is_main:
                    logger.log_checkpoint_artifact(path, step, last_eval, [f"step-{step}"])

        final = export_final(model, cfg, info)
        logger.log_final_model(final, last_eval) if info.is_main else None
        logger.summary({f"final/{k}": v for k, v in last_eval.items()})
        logger.finish(0)
    except BaseException:
        traceback.print_exc()
        logger.alert("run crashed", traceback.format_exc()[-500:])
        logger.finish(1)
        raise
    finally:
        cleanup()


if __name__ == "__main__":
    main(sys.argv[1:])
