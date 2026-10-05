"""Weights & Biases logging with three levels.

* `minimal`: loss, learning rate, evaluation metrics.
* `standard`: minimal plus gradient norm, throughput, step/data time, memory,
  evaluation sample tables, model summary, checkpoint artifacts, environment.
* `full` (everything): standard plus per-layer weight/gradient norms and
  update ratios, weight/gradient/activation histograms, activation statistics
  (forward hooks), `wandb.watch` with the model graph, training-data samples,
  per-rank straggler statistics, loss scale, non-finite-gradient alerts, a
  code snapshot and a dataset summary.

Collective-safety rule: methods that may touch sharded (FSDP) tensors or
gather across ranks (`param_stats`, `rank_timing`) MUST be called on every
rank; they return data only on rank 0. Every other method is a no-op off
rank 0.

Local records (independent of W&B, so they survive an offline or failed run):
every scalar passed to `log` is appended to `<run_dir>/metrics.jsonl`,
`summary` also writes `<run_dir>/summary.json`, and the configuration plus
environment go to `<run_dir>/run_info.json`.

Online fallback: `wandb_mode=online` is attempted first; with no credentials,
no network or a timeout, the run is automatically switched to `offline` (data
is stored locally) and `<run_dir>/sync_wandb.sh` is written so the run can be
uploaded later with `bash sync_wandb.sh`.
"""

import json
import os
import socket
import subprocess
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
import torch.distributed as dist

import dist_utils
import metrics_log
import progress

try:
    import wandb
except ImportError:  # Keep training usable without wandb installed.
    wandb = None

LEVELS = {"minimal": 0, "standard": 1, "full": 2}


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """Returns the local shard of a DTensor (FSDP2) or the tensor itself.

    Args:
        tensor: A plain tensor or a DTensor.

    Returns:
        A plain tensor.
    """
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _is_sharded(tensor: torch.Tensor) -> bool:
    """Returns whether a tensor is a sharded DTensor.

    Args:
        tensor: A plain tensor or a DTensor.

    Returns:
        True for DTensors.
    """
    return hasattr(tensor, "to_local")


def _subsample(items: list[Any], k: int) -> list[Any]:
    """Picks at most `k` evenly spaced items, keeping the first and last.

    Args:
        items: Source list.
        k: Maximum number of items to keep.

    Returns:
        The subsampled list in original order.
    """
    if len(items) <= k:
        return items
    index = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in sorted(set(index))]


def _histogram(values: torch.Tensor, bins: int = 64) -> Any:
    """Builds a `wandb.Histogram` from a tensor, ignoring non-finite values.

    Args:
        values: Tensor of any shape.
        bins: Number of histogram bins.

    Returns:
        A `wandb.Histogram`, or None if no finite value exists.
    """
    array = values.detach().float().cpu().numpy().ravel()
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    return wandb.Histogram(np_histogram=np.histogram(array, bins=bins))


class WandbLogger:
    """Rank-0 owner of the W&B run with level-dependent logging.

    Attributes:
        cfg: The project `Config`.
        info: Distributed environment description.
        run_dir: Directory for W&B files of this run.
        level: Numeric logging level (0 minimal, 1 standard, 2 full).
        enabled: Whether this process writes to W&B.
        run: The `wandb` run object (rank 0 only).
        mode: The W&B mode actually in use (`online`, `offline`, `disabled`);
            differs from `cfg.wandb_mode` after an automatic fallback.
        metrics: The local `MetricsWriter` (rank 0 only writes).
    """

    def __init__(
        self,
        cfg: Any,
        info: dist_utils.DistInfo,
        run_dir: str,
        resume_id: Optional[str] = None,
    ) -> None:
        """Starts (or resumes) the W&B run on rank 0.

        Args:
            cfg: The project `Config`.
            info: Distributed environment description.
            run_dir: Directory for W&B files.
            resume_id: Run id to resume, or None for a new run.
        """
        self.cfg, self.info, self.run_dir = cfg, info, run_dir
        self.level = LEVELS[cfg.wandb_level]
        self.enabled = (info.is_main and cfg.wandb_mode != "disabled"
                        and wandb is not None)
        self.run = None
        self._act_stats: dict[str, torch.Tensor] = {}
        self._act_hist: dict[str, torch.Tensor] = {}
        self._capture = False
        self._hooks: list[Any] = []
        self._summary: dict[str, Any] = {}
        self.mode = cfg.wandb_mode if self.enabled else "disabled"
        self.metrics = metrics_log.MetricsWriter(
            os.path.join(run_dir, "metrics.jsonl"),
            enabled=info.is_main and cfg.metrics_file)
        if info.is_main:
            os.makedirs(run_dir, exist_ok=True)
        if not self.enabled:
            self._write_run_info()
            return
        self.run = self._init_run(resume_id)
        wandb.define_metric("step")
        wandb.define_metric("*", step_metric="step")
        self.run.config.update(self._environment(), allow_val_change=True)
        self._write_run_info()

    @staticmethod
    def _has_credentials() -> bool:
        """Returns whether an online W&B login is configured.

        Returns:
            True if `WANDB_API_KEY` is set or a key is saved on this machine.
        """
        if os.environ.get("WANDB_API_KEY"):
            return True
        try:
            return bool(wandb.Api().api_key)
        except Exception:  # pylint: disable=broad-except
            return False  # Any failure to read credentials means "offline".

    def _init_run(self, resume_id: Optional[str]) -> Any:
        """Calls `wandb.init`, falling back from online to offline.

        Args:
            resume_id: Run id to resume, or None for a new run.

        Returns:
            The W&B run object.
        """
        cfg = self.cfg

        def start(mode: str) -> Any:
            return wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity or None,
                name=cfg.run_name,
                group=cfg.wandb_group or None,
                tags=[t for t in cfg.wandb_tags.split(",") if t] or None,
                config=cfg.to_dict(),
                dir=self.run_dir,
                mode=mode,
                id=resume_id,
                resume="allow" if resume_id else None,
                save_code=self.level >= 2 and cfg.log_code,
                settings=wandb.Settings(
                    init_timeout=cfg.wandb_init_timeout),
            )

        if self.mode == "online":
            reason = None
            if not self._has_credentials():
                reason = "no W&B credentials (set WANDB_API_KEY)"
            else:
                try:
                    return start("online")
                except Exception as error:  # pylint: disable=broad-except
                    reason = f"online init failed ({type(error).__name__})"
            progress.write(f"[wandb] {reason}: falling back to OFFLINE mode; "
                           f"sync later with `bash {self._sync_script()}`")
            self.mode = "offline"
        return start(self.mode)

    def _sync_script(self) -> str:
        """Writes `sync_wandb.sh` for uploading an offline run later.

        Returns:
            The script path (empty string off rank 0).
        """
        path = os.path.join(self.run_dir, "sync_wandb.sh")
        if self.info.is_main:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    "#!/usr/bin/env bash\n"
                    "# Uploads this run's offline W&B data. Needs network and\n"
                    "# WANDB_API_KEY (or `wandb login`). Safe to run twice.\n"
                    f"wandb sync {self.run_dir}/wandb/offline-run-*\n")
        return path

    def _write_run_info(self) -> None:
        """Writes `run_info.json` (config, environment, W&B mode)."""
        if not self.info.is_main:
            return
        info = {"config": self.cfg.to_dict(), "wandb_mode_requested":
                self.cfg.wandb_mode, "wandb_mode_used": self.mode,
                "wandb_run_id": self.run_id, **self._environment()}
        with open(os.path.join(self.run_dir, "run_info.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(info, handle, indent=2, default=str)

    def truncate_metrics(self, step: int) -> None:
        """Drops local metric records newer than `step` (see `metrics_log`).

        Args:
            step: Restored step on resume; -1 for a fresh run.
        """
        self.metrics.truncate_after(step)

    @property
    def run_id(self) -> Optional[str]:
        """The W&B run id (rank 0 with logging enabled), else None."""
        return self.run.id if self.run else None

    def _environment(self) -> dict[str, Any]:
        """Collects software and hardware information.

        Returns:
            Dict of environment facts (torch/CUDA versions, world size, git
            commit, ...).
        """
        env = {
            "env/torch": torch.__version__,
            "env/cuda": torch.version.cuda,
            "env/world_size": self.info.world_size,
            "env/backend": self.info.backend,
            "env/host": socket.gethostname(),
            "env/gpu": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else "cpu"),
            "env/global_batch": (self.cfg.batch_size * self.cfg.grad_accum
                                 * self.info.world_size),
        }
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL)
            env["env/git_commit"] = commit.decode().strip()
        except (OSError, subprocess.CalledProcessError):
            pass  # Not a git checkout; the commit is simply not recorded.
        return env

    def log(self, metrics: dict[str, Any], step: int) -> None:
        """Logs a dict of metrics at an optimizer step (rank 0 only).

        Args:
            metrics: Metric names to values or W&B media.
            step: Optimizer step used as the x-axis.
        """
        self.metrics.write(step, metrics)
        if self.enabled:
            wandb.log({**metrics, "step": step})

    def alert(self, title: str, text: str) -> None:
        """Sends a W&B alert (rank 0 only; failures are ignored).

        Args:
            title: Alert title.
            text: Alert body.
        """
        if self.enabled:
            try:
                wandb.alert(title=title, text=text)
            except Exception:  # pylint: disable=broad-except
                pass  # Alerts are best effort and must never stop training.

    def summary(self, values: dict[str, Any]) -> None:
        """Updates the run summary (rank 0 only).

        Args:
            values: Summary keys to values.
        """
        self._summary.update({k: v for k, v in values.items()
                              if isinstance(v, (int, float, str, bool))})
        if self.info.is_main:
            with open(os.path.join(self.run_dir, "summary.json"), "w",
                      encoding="utf-8") as handle:
                json.dump(self._summary, handle, indent=2)
        if self.enabled:
            self.run.summary.update(values)

    def log_model_overview(
        self, model: nn.Module, flops_fwd: Optional[float] = None
    ) -> None:
        """Logs parameter counts, architecture text and a parameter table.

        Call before wrapping or sharding the model.

        Args:
            model: The unwrapped model.
            flops_fwd: Forward FLOPs for one sample, if known.
        """
        if not self.enabled:
            return
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)
        summary = {"model/params_total": total,
                   "model/params_trainable": trainable,
                   "model/params_millions": round(total / 1e6, 3)}
        if flops_fwd:
            summary["model/flops_per_fwd_sample"] = flops_fwd
        self.summary(summary)
        if self.level < 1:
            return
        path = os.path.join(self.run_dir, "model_architecture.txt")
        with open(path, "w") as handle:
            handle.write(str(model))
        wandb.save(path, base_path=self.run_dir, policy="now")
        table = wandb.Table(
            columns=["name", "shape", "numel", "dtype", "requires_grad"])
        for name, param in model.named_parameters():
            table.add_data(name, str(tuple(param.shape)), param.numel(),
                           str(param.dtype), param.requires_grad)
        wandb.log({"model/parameter_table": table, "step": 0})

    def log_dataset_summary(self, summary: dict[str, Any]) -> None:
        """Stores a dataset summary in the run summary and config.

        Args:
            summary: JSON-able facts about the data.
        """
        if self.enabled and summary:
            prefixed = {f"data/{k}": v for k, v in summary.items()}
            self.summary(prefixed)
            self.run.config.update(prefixed, allow_val_change=True)

    def log_code(self, root: str = ".") -> None:
        """Snapshots source files into the run (full level only).

        Args:
            root: Directory to scan.
        """
        if self.enabled and self.level >= 2 and self.cfg.log_code:
            suffixes = (".py", ".sh", ".yaml", ".yml", ".json", ".md", ".txt")
            self.run.log_code(root, include_fn=lambda p: p.endswith(suffixes))

    def watch(self, model: nn.Module) -> None:
        """Enables `wandb.watch` (gradient/parameter histograms, graph).

        Skipped for FSDP, where the custom `param_stats` replaces it because
        hooks cannot see full tensors.

        Args:
            model: The non-sharded module.
        """
        if (not self.enabled or self.level < 2
                or self.cfg.strategy == "fsdp"):
            return
        try:
            wandb.watch(model, log="all", log_freq=self.cfg.hist_every,
                        log_graph=self.cfg.watch_graph)
        except Exception as error:  # pylint: disable=broad-except
            # Graph tracing can fail for dict-input models; histograms still
            # work, so retry without the graph.
            print(f"[wandb] watch(log_graph) failed ({error!r}); retrying")
            try:
                wandb.watch(model, log="all", log_freq=self.cfg.hist_every,
                            log_graph=False)
            except Exception as retry_error:  # pylint: disable=broad-except
                print(f"[wandb] watch failed: {retry_error!r}")

    def attach_activation_hooks(
        self, model: nn.Module, max_modules: int = 24
    ) -> None:
        """Registers forward hooks recording activation statistics.

        Records mean, std, abs-max and zero fraction (plus a histogram) of the
        outputs of leaf modules that own parameters. Hooks stay inert unless
        `capture(True)` was called, which `train.py` does only on histogram
        steps.

        Args:
            model: The unwrapped model.
            max_modules: Maximum number of modules to instrument.
        """
        if self.level < 2 or not self.cfg.log_activations:
            return
        leaves = [
            (name, module) for name, module in model.named_modules()
            if name and not list(module.children())
            and any(True for _ in module.parameters(recurse=False))
        ]
        for name, module in _subsample(leaves, max_modules):
            self._hooks.append(module.register_forward_hook(
                self._make_hook(name)))

    def _make_hook(self, name: str) -> Any:
        """Creates the forward hook for one module.

        Args:
            name: Qualified module name used in metric keys.

        Returns:
            The hook callable.
        """

        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            """Stores activation statistics when capturing is enabled."""
            if not self._capture:
                return
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(output, dict):
                tensor = next(iter(output.values()))
            if not torch.is_tensor(tensor) or not tensor.is_floating_point():
                return
            tensor = _local(tensor.detach()).float()
            self._act_stats[name] = torch.stack([
                tensor.mean(), tensor.std(), tensor.abs().max(),
                (tensor == 0).float().mean()])
            if len(self._act_hist) < self.cfg.max_hist_tensors:
                flat = tensor.flatten()
                if flat.numel() > 20000:  # 20k values give a fine histogram.
                    pick = torch.randint(0, flat.numel(), (20000,),
                                         device=flat.device)
                    flat = flat[pick]
                self._act_hist[name] = flat

        return hook

    def capture(self, on: bool) -> None:
        """Turns activation capturing on or off (clears old statistics).

        Args:
            on: Whether forward hooks should record statistics.
        """
        self._capture = on
        if on:
            self._act_stats.clear()
            self._act_hist.clear()

    @torch.no_grad()
    def param_stats(
        self, model: nn.Module, lr: float, step: int, histograms: bool
    ) -> None:
        """Logs per-parameter weight/gradient norms, update ratios, histograms.

        Must be called on EVERY rank after backward (and unscale) and before
        `optimizer.step()`; it contains a collective for sharded parameters.
        With FSDP2 the norms are exact (shard-local sums are all-reduced) but
        histograms show rank 0's shard only.

        Args:
            model: The (possibly wrapped) model.
            lr: Current learning rate, used for the update ratio.
            step: Optimizer step used as the x-axis.
            histograms: Whether to also log weight and gradient histograms.
        """
        if self.level < 2:
            return
        named = [(n, p) for n, p in model.named_parameters()
                 if p.requires_grad]
        named = _subsample(named, self.cfg.max_tracked_layers)
        if not named:
            return
        device = _local(named[0][1]).device
        zero = torch.zeros((), device=device)
        weight_sq = torch.stack(
            [_local(p).float().pow(2).sum() for _, p in named])
        grad_sq = torch.stack([
            _local(p.grad).float().pow(2).sum() if p.grad is not None
            else zero for _, p in named])
        nonfinite = torch.stack([
            (~torch.isfinite(_local(p.grad))).sum().float()
            if p.grad is not None else zero for _, p in named])
        packed = torch.cat([weight_sq, grad_sq, nonfinite])
        if any(_is_sharded(p) for _, p in named) and dist.is_initialized():
            dist.all_reduce(packed)  # Shard-local sums become global sums.
        if not self.enabled:
            return
        count = len(named)
        weight = packed[:count].sqrt().cpu()
        grad = packed[count:2 * count].sqrt().cpu()
        bad = packed[2 * count:].cpu()
        out: dict[str, Any] = {}
        for i, (name, _) in enumerate(named):
            out[f"weight_norm/{name}"] = weight[i].item()
            out[f"grad_norm/{name}"] = grad[i].item()
            # Relative step size; healthy values are roughly 1e-4 .. 1e-2.
            out[f"update_ratio/{name}"] = (
                lr * grad[i] / (weight[i] + 1e-12)).item()
        out["grad/nonfinite_elements"] = int(bad.sum().item())
        out["grad/layer_norm_max"] = float(grad.max())
        out["grad/layer_norm_min"] = float(grad.min())
        out["grad/layers_with_zero_grad"] = int((grad == 0).sum())
        if histograms:
            for name, param in _subsample(named, self.cfg.max_hist_tensors):
                hist = _histogram(_local(param))
                if hist is not None:
                    out[f"hist_weights/{name}"] = hist
                if param.grad is not None:
                    hist = _histogram(_local(param.grad))
                    if hist is not None:
                        out[f"hist_grads/{name}"] = hist
        self.log(out, step)

    def log_activations(self, step: int) -> None:
        """Logs the activation statistics captured by the forward hooks.

        Always turns capturing off afterwards, on every rank.

        Args:
            step: Optimizer step used as the x-axis.
        """
        if not (self.enabled and self.level >= 2 and self._act_stats):
            self.capture(False)
            return
        out: dict[str, Any] = {}
        for name, stats in self._act_stats.items():
            mean, std, abs_max, zero_frac = stats.cpu().tolist()
            out.update({f"act_mean/{name}": mean, f"act_std/{name}": std,
                        f"act_absmax/{name}": abs_max,
                        f"act_zero_frac/{name}": zero_frac})
        for name, flat in self._act_hist.items():
            hist = _histogram(flat)
            if hist is not None:
                out[f"hist_act/{name}"] = hist
        self.log(out, step)
        self.capture(False)

    def log_train(
        self,
        step: int,
        metrics: dict[str, float],
        lr_groups: list[float],
        samples_per_s: float,
        data_time: float,
        step_time: float,
        grad_norm: Optional[float],
        loss_scale: Optional[float],
        epoch: float,
    ) -> None:
        """Logs training scalars according to the logging level.

        Args:
            step: Optimizer step used as the x-axis.
            metrics: Mean training loss and metrics since the last log.
            lr_groups: Learning rate of each optimizer parameter group.
            samples_per_s: Global training throughput.
            data_time: Seconds this step waited for data.
            step_time: Seconds this step took.
            grad_norm: Pre-clip global gradient norm, if computed.
            loss_scale: fp16 loss scale, if used.
            epoch: Fractional epoch.
        """
        out: dict[str, Any] = {f"train/{k}": v for k, v in metrics.items()}
        out["train/lr"] = lr_groups[0]
        out["train/epoch"] = epoch
        if self.level >= 1:
            if grad_norm is not None:
                out["train/grad_norm_preclip"] = grad_norm
                if self.cfg.grad_clip:
                    out["train/clipped"] = float(grad_norm > self.cfg.grad_clip)
            out["perf/samples_per_s"] = samples_per_s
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

    def rank_timing(self, step_time: float, step: int) -> None:
        """Logs min/max step time across ranks to expose stragglers.

        Must be called on every rank (all-gather).

        Args:
            step_time: This rank's seconds for the last step.
            step: Optimizer step used as the x-axis.
        """
        if self.level < 2 or not self.info.distributed:
            return
        mine = torch.tensor([step_time], device=self.info.device)
        gathered = [torch.zeros_like(mine) for _ in range(self.info.world_size)]
        dist.all_gather(gathered, mine)
        if self.enabled:
            values = torch.cat(gathered).cpu().numpy()
            self.log({
                "perf/step_time_rank_min": float(values.min()),
                "perf/step_time_rank_max": float(values.max()),
                "perf/straggler_ratio": float(
                    values.max() / max(values.min(), 1e-9)),
            }, step)

    def log_eval(
        self,
        step: int,
        metrics: dict[str, float],
        samples: Optional[dict[str, Any]],
        split: str = "val",
    ) -> None:
        """Logs evaluation metrics and sample media.

        Args:
            step: Optimizer step used as the x-axis.
            metrics: Evaluation metrics.
            samples: W&B media from `data.log_samples` / `generate_samples`.
            split: Prefix for the keys.
        """
        out: dict[str, Any] = {f"{split}/{k}": v for k, v in metrics.items()}
        if samples and self.level >= 1:
            out.update({f"{split}_samples/{k}": v for k, v in samples.items()})
        self.log(out, step)

    def log_train_samples(
        self, step: int, samples: Optional[dict[str, Any]]
    ) -> None:
        """Logs media computed from training data (full level only).

        Args:
            step: Optimizer step used as the x-axis.
            samples: W&B media.
        """
        if samples and self.level >= 2:
            self.log({f"train_samples/{k}": v for k, v in samples.items()},
                     step)

    def log_checkpoint_artifact(
        self, ckpt_dir: str, step: int, metrics: dict[str, float],
        aliases: list[str],
    ) -> None:
        """Uploads a checkpoint directory as a W&B model artifact.

        Args:
            ckpt_dir: Checkpoint directory.
            step: Optimizer step stored in the artifact metadata.
            metrics: Latest evaluation metrics stored as metadata.
            aliases: Artifact aliases, for example `["step-500"]`.
        """
        if not (self.enabled and self.level >= 1
                and self.cfg.log_checkpoint_artifacts):
            return
        artifact = wandb.Artifact(
            f"{self.cfg.run_name}-ckpt", type="model",
            metadata={"step": step, **{k: float(v)
                                       for k, v in metrics.items()}})
        artifact.add_dir(ckpt_dir)
        self.run.log_artifact(artifact, aliases=aliases)

    def log_final_model(self, path: str, metrics: dict[str, float]) -> None:
        """Uploads the consolidated final weights as a W&B artifact.

        Args:
            path: Path of `final_model.pt`.
            metrics: Final evaluation metrics stored as metadata.
        """
        if not self.enabled:
            return
        artifact = wandb.Artifact(
            f"{self.cfg.run_name}-final", type="model",
            metadata={k: float(v) for k, v in metrics.items()})
        artifact.add_file(path)
        self.run.log_artifact(artifact, aliases=["latest", "final"])

    def finish(self, exit_code: int = 0) -> None:
        """Removes hooks and closes the W&B run.

        Args:
            exit_code: Process exit code reported to W&B.
        """
        self.metrics.close()
        if self.info.is_main and os.path.exists(self.metrics.path):
            metrics_log.export_csv(
                self.metrics.path,
                os.path.join(self.run_dir, "metrics.csv"))
        if self.enabled:
            for hook in self._hooks:
                hook.remove()
            wandb.finish(exit_code=exit_code)
            if self.mode == "offline":
                progress.write(
                    "[wandb] run stored OFFLINE; upload it later with "
                    f"`bash {self._sync_script()}`")

