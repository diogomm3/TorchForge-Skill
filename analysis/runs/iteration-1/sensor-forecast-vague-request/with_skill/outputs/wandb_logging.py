"""Weights & Biases logging with three levels.

minimal  : loss, lr, eval metrics.
standard : + grad norm, throughput, step-time breakdown, GPU memory, eval tables,
           run config / model summary, checkpoint artifacts.
full     : EVERYTHING above + per-layer weight/grad norms and update ratios, weight
           and gradient histograms, activation statistics + histograms (forward
           hooks), wandb.watch with model graph, train-data samples at step 0,
           prediction tables during training, per-rank straggler stats, loss-scale,
           non-finite-gradient alerts, code snapshot, dataset summary.

Collective-safety rule: methods that may touch sharded (FSDP) tensors or all-gather
across ranks (`param_stats`, `rank_timing`) MUST be called on every rank; they
return data only on rank 0. Everything else is a no-op off rank 0.
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

try:
    import wandb
except ImportError:  # keep training usable without wandb installed
    wandb = None

LEVELS = {"minimal": 0, "standard": 1, "full": 2}


def _local(t: torch.Tensor) -> torch.Tensor:
    """Local shard of a DTensor (FSDP2), or the tensor itself."""
    return t.to_local() if hasattr(t, "to_local") else t


def _is_sharded(t: torch.Tensor) -> bool:
    return hasattr(t, "to_local")


def _subsample(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def _hist(x: torch.Tensor, bins: int = 64):
    arr = x.detach().float().cpu().numpy().ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return wandb.Histogram(np_histogram=np.histogram(arr, bins=bins))


class WandbLogger:
    def __init__(self, cfg, info, run_dir: str, resume_id: str | None = None):
        self.cfg, self.info, self.run_dir = cfg, info, run_dir
        self.level = LEVELS[cfg.wandb_level]
        self.enabled = info.is_main and cfg.wandb_mode != "disabled" and wandb is not None
        self.run = None
        self._act_stats: dict[str, torch.Tensor] = {}
        self._act_hist: dict[str, torch.Tensor] = {}
        self._capture = False
        self._hooks = []
        self._t_last = time.perf_counter()
        if self.enabled:
            os.makedirs(run_dir, exist_ok=True)
            self.run = wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity or None,
                name=cfg.run_name,
                group=cfg.wandb_group or None,
                tags=[t for t in cfg.wandb_tags.split(",") if t] or None,
                config=cfg.to_dict(),
                dir=run_dir,
                mode=cfg.wandb_mode,
                id=resume_id,
                resume="allow" if resume_id else None,
                save_code=self.level >= 2 and cfg.log_code,
            )
            wandb.define_metric("step")
            wandb.define_metric("*", step_metric="step")
            self.run.config.update(self._environment(), allow_val_change=True)

    # ------------------------------------------------------------------ misc
    @property
    def run_id(self) -> str | None:
        return self.run.id if self.run else None

    def _environment(self) -> dict:
        env = {
            "env/torch": torch.__version__,
            "env/cuda": torch.version.cuda,
            "env/world_size": self.info.world_size,
            "env/backend": self.info.backend,
            "env/host": socket.gethostname(),
            "env/gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "env/global_batch": self.cfg.batch_size * self.cfg.grad_accum * self.info.world_size,
        }
        try:
            env["env/git_commit"] = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            pass
        return env

    def log(self, metrics: dict[str, Any], step: int):
        if self.enabled:
            wandb.log({**metrics, "step": step})

    def alert(self, title: str, text: str):
        if self.enabled:
            try:
                wandb.alert(title=title, text=text)
            except Exception:
                pass

    def summary(self, d: dict):
        if self.enabled:
            self.run.summary.update(d)

    # --------------------------------------------------------- run start-up
    def log_model_overview(self, model: torch.nn.Module, flops_fwd: float | None = None):
        """Parameter counts, architecture text, per-module table. Call before wrapping/sharding."""
        if not self.enabled:
            return
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        s = {"model/params_total": total, "model/params_trainable": trainable,
             "model/params_millions": round(total / 1e6, 3)}
        if flops_fwd:
            s["model/flops_per_fwd_sample"] = flops_fwd
        self.summary(s)
        if self.level >= 1:
            arch = str(model)
            path = os.path.join(self.run_dir, "model_architecture.txt")
            with open(path, "w") as f:
                f.write(arch)
            wandb.save(path, base_path=self.run_dir, policy="now")
            tbl = wandb.Table(columns=["name", "shape", "numel", "dtype", "requires_grad"])
            for n, p in model.named_parameters():
                tbl.add_data(n, str(tuple(p.shape)), p.numel(), str(p.dtype), p.requires_grad)
            wandb.log({"model/parameter_table": tbl, "step": 0})

    def log_dataset_summary(self, d: dict):
        if self.enabled and d:
            self.summary({f"data/{k}": v for k, v in d.items()})
            self.run.config.update({f"data/{k}": v for k, v in d.items()}, allow_val_change=True)

    def log_code(self, root: str = "."):
        if self.enabled and self.level >= 2 and self.cfg.log_code:
            self.run.log_code(root, include_fn=lambda p: p.endswith((".py", ".sh", ".yaml", ".yml", ".json", ".md", ".txt")))

    def watch(self, model: torch.nn.Module):
        """wandb.watch gives gradient+parameter histograms and the model graph.
        Only valid for non-sharded modules; with FSDP the custom hooks below are used instead."""
        if not (self.enabled and self.level >= 2) or self.cfg.strategy == "fsdp":
            return
        try:
            wandb.watch(model, log="all", log_freq=self.cfg.hist_every, log_graph=self.cfg.watch_graph)
        except Exception as e:  # graph tracing can fail on dict-input models; histograms still work
            print(f"[wandb] watch(log_graph) failed ({e!r}); retrying without graph")
            try:
                wandb.watch(model, log="all", log_freq=self.cfg.hist_every, log_graph=False)
            except Exception as e2:
                print(f"[wandb] watch failed: {e2!r}")

    # ------------------------------------------------------ activation hooks
    def attach_activation_hooks(self, model: torch.nn.Module, max_modules: int = 24):
        """Record mean/std/abs-max/zero-fraction (+ a histogram) of outputs of leaf modules.
        Hooks are inert unless `self._capture` is set, which train.py does only on hist steps."""
        if self.level < 2 or not self.cfg.log_activations:
            return
        leaves = [(n, m) for n, m in model.named_modules()
                  if n and len(list(m.children())) == 0 and any(True for _ in m.parameters(recurse=False))]
        for name, m in _subsample(leaves, max_modules):
            self._hooks.append(m.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(_m, _inp, out):
            if not self._capture:
                return
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(out, dict):
                t = next(iter(out.values()))
            if not torch.is_tensor(t) or not t.is_floating_point():
                return
            t = _local(t.detach()).float()
            self._act_stats[name] = torch.stack([t.mean(), t.std(), t.abs().max(), (t == 0).float().mean()])
            if len(self._act_hist) < self.cfg.max_hist_tensors:
                flat = t.flatten()
                if flat.numel() > 20000:  # subsample: histogram of 20k values is plenty
                    flat = flat[torch.randint(0, flat.numel(), (20000,), device=flat.device)]
                self._act_hist[name] = flat
        return hook

    def capture(self, on: bool):
        self._capture = on
        if on:
            self._act_stats.clear()
            self._act_hist.clear()

    # ------------------------------------------------- per-layer statistics
    @torch.no_grad()
    def param_stats(self, model: torch.nn.Module, lr: float, step: int, histograms: bool):
        """Per-parameter weight norm, grad norm, update/weight ratio (+ histograms).
        Call on EVERY rank after backward (and unscale), before optimizer.step()/zero_grad()."""
        if self.level < 2:
            return
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        named = _subsample(named, self.cfg.max_tracked_layers)
        if not named:
            return
        dev = _local(named[0][1]).device
        w_sq = torch.stack([_local(p).float().pow(2).sum() for _, p in named])
        g_sq = torch.stack([_local(p.grad).float().pow(2).sum() if p.grad is not None
                            else torch.zeros((), device=dev) for _, p in named])
        nonfinite = torch.stack([(~torch.isfinite(_local(p.grad))).sum().float() if p.grad is not None
                                 else torch.zeros((), device=dev) for _, p in named])
        packed = torch.cat([w_sq, g_sq, nonfinite])
        if any(_is_sharded(p) for _, p in named) and dist.is_initialized():
            dist.all_reduce(packed)  # shard-local sums -> global
        if not self.enabled:
            return
        k = len(named)
        w, g, nf = packed[:k].sqrt().cpu(), packed[k:2 * k].sqrt().cpu(), packed[2 * k:].cpu()
        out = {}
        for i, (n, _) in enumerate(named):
            out[f"weight_norm/{n}"] = w[i].item()
            out[f"grad_norm/{n}"] = g[i].item()
            out[f"update_ratio/{n}"] = (lr * g[i] / (w[i] + 1e-12)).item()  # ~ relative step size; healthy ~1e-3
        out["grad/nonfinite_elements"] = int(nf.sum().item())
        out["grad/layer_norm_max"] = float(g.max())
        out["grad/layer_norm_min"] = float(g.min())
        out["grad/layers_with_zero_grad"] = int((g == 0).sum())
        if histograms:
            hs = _subsample(named, self.cfg.max_hist_tensors)
            for n, p in hs:  # NB: with FSDP2 this is rank 0's shard only (documented approximation)
                h = _hist(_local(p))
                if h is not None:
                    out[f"hist_weights/{n}"] = h
                if p.grad is not None:
                    h = _hist(_local(p.grad))
                    if h is not None:
                        out[f"hist_grads/{n}"] = h
        self.log(out, step)

    def log_activations(self, step: int):
        if not (self.enabled and self.level >= 2 and self._act_stats):
            self.capture(False)  # also on non-main ranks, so hooks go inert everywhere
            return
        out = {}
        for name, s in self._act_stats.items():
            m, sd, mx, z = s.cpu().tolist()
            out.update({f"act_mean/{name}": m, f"act_std/{name}": sd,
                        f"act_absmax/{name}": mx, f"act_zero_frac/{name}": z})
        for name, flat in self._act_hist.items():
            h = _hist(flat)
            if h is not None:
                out[f"hist_act/{name}"] = h
        self.log(out, step)
        self.capture(False)

    # ------------------------------------------------------------ scalars
    def log_train(self, step: int, metrics: dict, lr_groups: list[float], tokens_or_samples_per_s: float,
                  data_time: float, step_time: float, grad_norm: float | None, loss_scale: float | None,
                  epoch: float):
        out = {f"train/{k}": v for k, v in metrics.items()}
        out["train/lr"] = lr_groups[0]
        out["train/epoch"] = epoch
        if self.level >= 1:
            if grad_norm is not None:
                out["train/grad_norm_preclip"] = grad_norm
                if self.cfg.grad_clip:
                    out["train/clipped"] = float(grad_norm > self.cfg.grad_clip)
            out["perf/samples_per_s"] = tokens_or_samples_per_s
            out["perf/step_time_s"] = step_time
            out["perf/data_time_s"] = data_time
            out["perf/data_wait_frac"] = data_time / max(step_time, 1e-9)
            if torch.cuda.is_available():
                out["mem/allocated_gb"] = torch.cuda.memory_allocated() / 1e9
                out["mem/reserved_gb"] = torch.cuda.memory_reserved() / 1e9
                out["mem/peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if self.level >= 2:
            for i, lr in enumerate(lr_groups):
                out[f"train/lr_group{i}"] = lr
            if loss_scale is not None:
                out["train/loss_scale"] = loss_scale
        self.log(out, step)

    def rank_timing(self, step_time: float, step: int):
        """All ranks: gather step times to spot stragglers (slow node / data skew)."""
        if self.level < 2 or not self.info.distributed:
            return
        t = torch.tensor([step_time], device=self.info.device)
        gathered = [torch.zeros_like(t) for _ in range(self.info.world_size)]
        dist.all_gather(gathered, t)
        if self.enabled:
            v = torch.cat(gathered).cpu().numpy()
            self.log({"perf/step_time_rank_min": float(v.min()), "perf/step_time_rank_max": float(v.max()),
                      "perf/straggler_ratio": float(v.max() / max(v.min(), 1e-9))}, step)

    def log_eval(self, step: int, metrics: dict, samples: dict | None, split: str = "val"):
        out = {f"{split}/{k}": v for k, v in metrics.items()}
        if samples and self.level >= 1:
            out.update({f"{split}_samples/{k}": v for k, v in samples.items()})
        self.log(out, step)

    def log_train_samples(self, step: int, samples: dict | None):
        if samples and self.level >= 2:
            self.log({f"train_samples/{k}": v for k, v in samples.items()}, step)

    # ---------------------------------------------------------- artifacts
    def log_checkpoint_artifact(self, ckpt_dir: str, step: int, metrics: dict, aliases: list[str]):
        if not (self.enabled and self.level >= 1 and self.cfg.log_checkpoint_artifacts):
            return
        art = wandb.Artifact(f"{self.cfg.run_name}-ckpt", type="model",
                             metadata={"step": step, **{k: float(v) for k, v in metrics.items()}})
        art.add_dir(ckpt_dir)
        self.run.log_artifact(art, aliases=aliases)

    def log_final_model(self, path: str, metrics: dict):
        if not self.enabled:
            return
        art = wandb.Artifact(f"{self.cfg.run_name}-final", type="model", metadata={k: float(v) for k, v in metrics.items()})
        art.add_file(path)
        self.run.log_artifact(art, aliases=["latest", "final"])

    def finish(self, exit_code: int = 0):
        if self.enabled:
            for h in self._hooks:
                h.remove()
            wandb.finish(exit_code=exit_code)
