"""Multi-GPU (DDP) sensor forecaster with extensive W&B logging.

  torchrun --standalone --nproc_per_node=N train.py --csv sensors.csv
  python train.py --csv sensors.csv            # single process / CPU
"""
import argparse, json, math, os, random, socket, time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from forecast.data import load_csv, split_and_normalize, WindowDataset
from forecast.model import Forecaster, count_params
from forecast.dist import setup, cleanup, allreduce_sum


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="sensors.csv")
    p.add_argument("--context", type=int, default=96)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--train_frac", type=float, default=0.7)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (0 = off)")
    p.add_argument("--batch_size", type=int, default=64, help="PER-GPU batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="base LR for global batch 256; scaled by sqrt(global/256)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--amp", type=int, default=1, help="bf16 autocast on CUDA")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--hist_every", type=int, default=50, help="steps between weight/grad histograms")
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--run_name", default=None)
    p.add_argument("--project", default="sensor-forecast")
    p.add_argument("--resume", default=None)
    p.add_argument("--no_wandb", action="store_true")
    return p.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, device, amp, mean_t, std_t):
    """Returns dict with distributed-aggregated metrics (normalized + original units), per-sensor and per-horizon,
    and the persistence baseline on the same windows."""
    model.eval()
    H, S = loader.dataset.H, mean_t.numel()
    se = torch.zeros(H, S, device=device, dtype=torch.float64)
    ae = torch.zeros(H, S, device=device, dtype=torch.float64)
    base_se = torch.zeros(H, S, device=device, dtype=torch.float64)
    cnt = torch.zeros(1, device=device, dtype=torch.float64)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            p = model(x)
        d = p.float() - y
        b = x[:, -1:, :] - y
        se += (d ** 2).sum(0).double(); ae += d.abs().sum(0).double(); base_se += (b ** 2).sum(0).double()
        cnt += x.shape[0]
    for t in (se, ae, base_se, cnt):
        allreduce_sum(t)
    n = cnt.item()
    mse_hs, mae_hs, base_hs = (se / n).cpu(), (ae / n).cpu(), (base_se / n).cpu()
    std = std_t.cpu().double()
    return {
        "n": int(n), "mse": mse_hs.mean().item(), "mae": mae_hs.mean().item(), "baseline_mse": base_hs.mean().item(),
        "rmse_orig": ((mse_hs * std ** 2).mean().sqrt()).item(),
        "mse_per_sensor": mse_hs.mean(0).tolist(), "baseline_per_sensor": base_hs.mean(0).tolist(),
        "mse_per_horizon": mse_hs.mean(1).tolist(), "baseline_per_horizon": base_hs.mean(1).tolist(),
    }


def main():
    a = get_args()
    ddp, rank, world, local, device = setup()
    main_proc = rank == 0
    seed_all(a.seed + rank)
    use_amp = bool(a.amp) and device.type == "cuda"
    run_name = a.run_name or time.strftime("run-%Y%m%d-%H%M%S")
    out = os.path.join(a.out_dir, run_name)
    if main_proc:
        os.makedirs(out, exist_ok=True)

    # ---- data
    x, cols = load_csv(a.csv)
    z, tr, va, te, mean, std = split_and_normalize(x, a.train_frac, a.val_frac)
    ds_tr = WindowDataset(z, *tr, a.context, a.horizon)
    ds_va = WindowDataset(z, *va, a.context, a.horizon, ctx_from_prev=True)
    ds_te = WindowDataset(z, *te, a.context, a.horizon, ctx_from_prev=True)
    smp = DistributedSampler(ds_tr, world, rank, shuffle=True, drop_last=True, seed=a.seed) if ddp else None
    dl_tr = DataLoader(ds_tr, a.batch_size, sampler=smp, shuffle=smp is None, drop_last=True,
                       num_workers=a.workers, pin_memory=device.type == "cuda")

    def eval_loader(ds):
        s = DistributedSampler(ds, world, rank, shuffle=False, drop_last=False) if ddp else None
        return DataLoader(ds, 256, sampler=s, shuffle=False, num_workers=a.workers)
    # NOTE: DistributedSampler pads (repeats a few samples) to equalize ranks when len % world != 0;
    # with <= world-1 duplicates the metric bias is negligible (documented in README).
    dl_va, dl_te = eval_loader(ds_va), eval_loader(ds_te)

    # ---- model
    model = Forecaster(len(cols), a.context, a.horizon, a.d_model, a.nhead, a.layers, a.d_model * 2, a.dropout).to(device)
    n_params = count_params(model)
    raw = model
    if ddp:
        model = DDP(model, device_ids=[local] if device.type == "cuda" else None)
    global_bs = a.batch_size * world
    lr = a.lr * math.sqrt(global_bs / 256)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.weight_decay)
    steps_per_epoch = len(dl_tr)
    total_steps = a.epochs * steps_per_epoch
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)

    def lr_at(s):
        if s < a.warmup_steps:
            return lr * (s + 1) / a.warmup_steps
        pr = (s - a.warmup_steps) / max(1, total_steps - a.warmup_steps)
        return 0.5 * lr * (1 + math.cos(math.pi * min(1.0, pr)))

    mean_t, std_t = torch.tensor(mean, device=device), torch.tensor(std, device=device)
    step, start_epoch, best_val, bad = 0, 0, float("inf"), 0

    if a.resume:  # checkpoint holds model/opt/step/best so a restart continues the same run
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, start_epoch, best_val = ck["step"], ck["epoch"] + 1, ck["best_val"]

    # ---- wandb (rank 0 only)
    wb = None
    if main_proc and not a.no_wandb:
        import wandb
        wb = wandb.init(project=a.project, name=run_name, config={
            **vars(a), "world_size": world, "global_batch_size": global_bs, "scaled_lr": lr, "n_params": n_params,
            "n_train_windows": len(ds_tr), "n_val_windows": len(ds_va), "n_test_windows": len(ds_te),
            "sensors": cols, "split_rows": {"train": tr, "val": va, "test": te},
            "device": str(device), "hostname": socket.gethostname(), "torch": torch.__version__,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }, resume="allow" if a.resume else None)
        wandb.define_metric("train/*", step_metric="global_step")
        wandb.define_metric("sys/*", step_metric="global_step")
        wandb.define_metric("grads/*", step_metric="global_step")
        wandb.define_metric("val/*", step_metric="epoch")
        wandb.define_metric("val/mse", summary="min"); wandb.define_metric("val/skill_vs_persistence", summary="max")
        wandb.watch(raw, log=None)  # topology; histograms done manually below at controlled frequency
        wandb.summary["n_params"] = n_params
        # Raw data overview
        wandb.log({"data/sample_table": wandb.Table(columns=["sensor", "mean", "std", "min", "max"],
                   data=[[c, float(mean[i]), float(std[i]), float(x[:, i].min()), float(x[:, i].max())]
                         for i, c in enumerate(cols)])})
        print(f"[rank0] world={world} device={device} params={n_params:,} train/val/test windows="
              f"{len(ds_tr)}/{len(ds_va)}/{len(ds_te)} global_bs={global_bs} lr={lr:.2e} steps/epoch={steps_per_epoch}", flush=True)

    def log_hists():
        h = {}
        for n_, p in raw.named_parameters():
            h[f"weights/{n_}"] = wandb.Histogram(p.detach().float().cpu().numpy())
            if p.grad is not None:
                h[f"gradhist/{n_}"] = wandb.Histogram(p.grad.detach().float().cpu().numpy())
        wandb.log(h, step=None, commit=False)

    def plot_forecast(model_, epoch, tag):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        model_.eval()
        i = len(ds_va) // 2
        xx, yy = ds_va[i]
        with torch.no_grad():
            pp = raw(xx[None].to(device)).float().cpu()[0]
        fig, axs = plt.subplots(len(cols), 1, figsize=(8, 1.6 * len(cols)), sharex=True)
        L, H = a.context, a.horizon
        for s_, ax in enumerate(np.atleast_1d(axs)):
            ax.plot(range(L), xx[:, s_], c="gray"); ax.plot(range(L, L + H), yy[:, s_], c="C0", label="truth")
            ax.plot(range(L, L + H), pp[:, s_], c="C3", label="pred"); ax.set_ylabel(cols[s_], fontsize=7)
        np.atleast_1d(axs)[0].legend(fontsize=7); fig.suptitle(f"{tag} val window, epoch {epoch} (normalized)")
        fig.tight_layout()
        im = wandb.Image(fig); plt.close(fig); return im

    scaler_dtype = torch.bfloat16
    stop = False
    t_start = time.time()
    for epoch in range(start_epoch, a.epochs):
        if smp: smp.set_epoch(epoch)
        model.train()
        ep_loss = torch.zeros(2, device=device, dtype=torch.float64)
        t_ep, samples_ep = time.time(), 0
        t_data = t_comp = 0.0
        t_mark = time.time()
        for x_b, y_b in dl_tr:
            t_data += time.time() - t_mark
            t0 = time.time()
            for g in opt.param_groups: g["lr"] = lr_at(step)
            x_b, y_b = x_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=scaler_dtype, enabled=use_amp):
                pred = model(x_b)
            loss = nn.functional.mse_loss(pred.float(), y_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            do_hist = wb is not None and step % a.hist_every == 0
            if do_hist: log_hists()  # before opt.step so grads are populated
            opt.step()
            if device.type == "cuda": torch.cuda.synchronize()
            t_comp += time.time() - t0
            ep_loss[0] += loss.detach().double() * x_b.shape[0]; ep_loss[1] += x_b.shape[0]
            samples_ep += x_b.shape[0] * world
            step += 1
            if wb is not None and (step % a.log_every == 0 or step == 1):
                dt = time.time() - t_ep
                d = {"global_step": step, "epoch": epoch + (step - epoch * steps_per_epoch) / steps_per_epoch,
                     "train/loss": loss.item(), "train/lr": opt.param_groups[0]["lr"],
                     "grads/global_norm_preclip": gnorm.item(), "grads/clipped": float(gnorm.item() > a.grad_clip),
                     "train/samples_per_sec_global": samples_ep / max(dt, 1e-9),
                     "sys/step_time_compute_s": t_comp / max(1, (step - epoch * steps_per_epoch)),
                     "sys/data_wait_frac": t_data / max(1e-9, t_data + t_comp),
                     "sys/elapsed_min": (time.time() - t_start) / 60}
                if device.type == "cuda":
                    d["sys/gpu_mem_alloc_mb"] = torch.cuda.memory_allocated() / 2**20
                    d["sys/gpu_mem_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
                if not math.isfinite(loss.item()):
                    wandb.alert(title="NaN loss", text=f"step {step}")
                wb.log(d)
            t_mark = time.time()
            if a.max_steps and step >= a.max_steps:
                stop = True; break

        allreduce_sum(ep_loss)
        train_loss = (ep_loss[0] / ep_loss[1]).item()
        v = evaluate(model, dl_va, device, use_amp, mean_t, std_t)
        skill = 1 - v["mse"] / v["baseline_mse"]
        # early-stopping decision must be identical on all ranks: v is already all-reduced.
        improved = v["mse"] < best_val
        if improved:
            best_val, bad = v["mse"], 0
            if main_proc:
                torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                            "best_val": best_val, "args": vars(a), "mean": mean, "std": std, "cols": cols},
                           os.path.join(out, "best.pt"))
        else:
            bad += 1
        if main_proc:
            torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                        "best_val": best_val, "args": vars(a), "mean": mean, "std": std, "cols": cols},
                       os.path.join(out, "last.pt"))
            print(f"[epoch {epoch}] step={step} train_loss={train_loss:.4f} val_mse={v['mse']:.4f} "
                  f"persistence_mse={v['baseline_mse']:.4f} skill={skill:+.3f} best={best_val:.4f} "
                  f"({time.time()-t_ep:.1f}s)", flush=True)
        if wb is not None:
            d = {"epoch": epoch + 1, "val/mse": v["mse"], "val/mae": v["mae"], "val/rmse_original_units": v["rmse_orig"],
                 "val/persistence_mse": v["baseline_mse"], "val/skill_vs_persistence": skill,
                 "val/epoch_train_loss": train_loss, "val/bad_epochs": bad, "val/n_windows": v["n"],
                 "val/epoch_time_s": time.time() - t_ep, "global_step": step}
            for i, c in enumerate(cols):
                d[f"val_sensor/{c}_mse"] = v["mse_per_sensor"][i]
                d[f"val_sensor/{c}_persistence_mse"] = v["baseline_per_sensor"][i]
            wb.log(d)
            wb.log({"val/mse_by_horizon": wandb.plot.line_series(
                xs=list(range(1, a.horizon + 1)), ys=[v["mse_per_horizon"], v["baseline_per_horizon"]],
                keys=["model", "persistence"], title=f"Val MSE by horizon (epoch {epoch})", xname="steps ahead"),
                "val/forecast_example": plot_forecast(raw, epoch, "val")}, commit=True)
        if stop or bad >= a.patience:
            if main_proc: print(f"stopping: {'max_steps' if stop else 'early stop'} at step {step}", flush=True)
            break

    # ---- final test with best checkpoint
    if dist.is_initialized(): dist.barrier()
    best_path = os.path.join(out, "best.pt")
    if os.path.exists(best_path):
        raw.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    t = evaluate(model, dl_te, device, use_amp, mean_t, std_t)
    if main_proc:
        skill = 1 - t["mse"] / t["baseline_mse"]
        print(f"[test] mse={t['mse']:.4f} mae={t['mae']:.4f} persistence_mse={t['baseline_mse']:.4f} "
              f"skill={skill:+.3f} rmse_orig_units={t['rmse_orig']:.4f}", flush=True)
        json.dump({**t, "skill": skill, "best_val_mse": best_val, "steps": step, "sensors": cols},
                  open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
        if wb is not None:
            for k in ("mse", "mae", "baseline_mse", "rmse_orig"):
                wb.summary[f"test/{k}"] = t[k]
            wb.summary["test/skill_vs_persistence"] = skill
            wb.summary["total_train_min"] = (time.time() - t_start) / 60
            wb.log({"test/per_sensor": wandb.Table(columns=["sensor", "model_mse", "persistence_mse"],
                    data=[[c, t["mse_per_sensor"][i], t["baseline_per_sensor"][i]] for i, c in enumerate(cols)])})
            art = wandb.Artifact(f"forecaster-{run_name}", type="model", metadata={"test_mse": t["mse"], "val_best": best_val})
            if os.path.exists(best_path): art.add_file(best_path)
            wb.log_artifact(art)
            wb.finish()
    cleanup()


if __name__ == "__main__":
    main()
