"""Distributed training: DDP or FSDP2, W&B logging, DCP checkpoints, resume.

Usage:
    torchrun --standalone --nproc_per_node=N train.py --max_steps 2000
    python train.py ...            # single process (CPU or one GPU)

The model and data are plugged in through `model.py` and `data.py`; see their
module docstrings for the contracts. All settings are flags defined in
`config.py`.
"""

import glob
import itertools
import math
import os
import random
import shutil
import signal
import sys
import time
import traceback
from typing import Any, Callable, Iterator, Optional

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import state_dict as dcp_state
from torch.utils import data as torch_data

import config
import data as data_mod
import dist_utils
import model as model_mod
import progress
import wandb_logging

# Set by the SIGTERM handler; checked at logging boundaries so that a
# pre-empted job checkpoints before exiting.
_STOP_REQUESTED = {"flag": False}


def _on_sigterm(*args: Any) -> None:
    """Requests a graceful stop (checkpoint, then exit) on SIGTERM.

    Args:
        *args: Signal number and frame passed by `signal`; unused.
    """
    _STOP_REQUESTED["flag"] = True


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Moves every tensor of a batch dict to a device.

    Args:
        batch: Batch dict; non-tensor values are passed through.
        device: Target device.

    Returns:
        A new dict with tensors on `device`.
    """
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def to_cpu(value: Any) -> Any:
    """Detaches tensors (recursively through dicts) and moves them to CPU.

    Floating-point tensors are converted to float32 for W&B/NumPy.

    Args:
        value: A tensor, dict, or anything else.

    Returns:
        The CPU copy; non-tensor leaves are returned unchanged.
    """
    if torch.is_tensor(value):
        value = value.detach()
        return value.float().cpu() if value.is_floating_point() else value.cpu()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    return value


def batch_size_of(batch: dict[str, Any]) -> int:
    """Returns the leading dimension of the first tensor in a batch.

    Args:
        batch: Batch dict.

    Returns:
        The batch size, or 1 if the batch holds no tensors.
    """
    for value in batch.values():
        if torch.is_tensor(value):
            return value.shape[0]
    return 1


def build_optimizer(
    model: nn.Module, cfg: config.Config, device: torch.device
) -> torch.optim.Optimizer:
    """Builds AdamW with no weight decay on biases and norm parameters.

    Args:
        model: The (possibly wrapped) model.
        cfg: Project configuration.
        device: Training device; the fused kernel is used on CUDA.

    Returns:
        The optimizer.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            is_vector = param.ndim < 2 or name.endswith(".bias")
            (no_decay if is_vector else decay).append(param)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    kwargs: dict[str, Any] = dict(lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: config.Config
) -> torch.optim.lr_scheduler.LRScheduler:
    """Builds linear warm-up followed by cosine/linear/constant decay.

    Args:
        optimizer: The optimizer to schedule.
        cfg: Project configuration.

    Returns:
        A `LambdaLR` scheduler stepped once per optimizer step.
    """

    def factor(step: int) -> float:
        """Returns the learning-rate multiplier at `step`."""
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        if cfg.schedule == "constant":
            return 1.0
        progress = min(1.0, (step - cfg.warmup_steps)
                       / max(1, cfg.max_steps - cfg.warmup_steps))
        if cfg.schedule == "linear":
            return 1.0 - (1.0 - cfg.min_lr_ratio) * progress
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_loader(
    dataset: torch_data.Dataset,
    cfg: config.Config,
    info: dist_utils.DistInfo,
    train: bool,
) -> tuple[torch_data.DataLoader, torch_data.DistributedSampler]:
    """Builds a rank-sharded DataLoader.

    Training uses `drop_last=True` so every rank runs the same number of
    steps; validation pads so every rank sees the same number of batches.

    Args:
        dataset: Map-style dataset.
        cfg: Project configuration.
        info: Distributed environment description.
        train: Whether this is the (shuffled) training loader.

    Returns:
        The loader and its sampler (needed for `set_epoch`).
    """
    sampler = torch_data.DistributedSampler(
        dataset, num_replicas=info.world_size, rank=info.rank, shuffle=train,
        seed=cfg.seed, drop_last=train)
    # A private generator keeps `iter(loader)` (it draws a base seed) from
    # consuming the global RNG, which would desynchronise dropout after a
    # resume.
    kwargs: dict[str, Any] = dict(
        num_workers=cfg.num_workers, pin_memory=info.device.type == "cuda",
        drop_last=train, collate_fn=getattr(data_mod, "collate_fn", None))
    if cfg.num_workers > 0:
        kwargs.update(persistent_workers=True,
                      prefetch_factor=cfg.prefetch_factor)
    loader = torch_data.DataLoader(
        dataset, batch_size=cfg.batch_size, sampler=sampler,
        generator=torch.Generator().manual_seed(cfg.seed), **kwargs)
    return loader, sampler


def batches_forever(
    loader: torch_data.DataLoader,
    sampler: torch_data.DistributedSampler,
    start_micro: int,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yields `(epoch, batch)` forever, resuming mid-epoch if needed.

    On resume the already consumed micro-batches of the current epoch are
    skipped by iterating over them (cheap for in-memory data, slower for heavy
    decode pipelines).

    Args:
        loader: The training loader.
        sampler: The loader's `DistributedSampler`.
        start_micro: Number of micro-batches consumed before resuming.

    Yields:
        The epoch index and the next CPU batch.
    """
    epoch, skip = divmod(start_micro, len(loader))
    while True:
        sampler.set_epoch(epoch)
        iterator = iter(loader)
        if skip:
            iterator = itertools.islice(iterator, skip, None)
            skip = 0
        for batch in iterator:
            yield epoch, batch
        epoch += 1


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch_data.DataLoader,
    cfg: config.Config,
    info: dist_utils.DistInfo,
    autocast: Callable[[], Any],
    desc: str = "eval",
    position: int = 2,
    leave: bool = False,
    collect: Optional[Callable[[dict[str, Any], dict[str, Any]], None]] = None,
) -> tuple[dict[str, float], Optional[tuple[Any, Any]]]:
    """Evaluates on a split with exact cross-rank aggregation.

    Every rank evaluates its shard; weighted sums are all-reduced, so the
    result is not a mean of per-rank means. Rank 0 shows a tqdm bar over the
    batches.

    Args:
        model: The (wrapped, possibly compiled) model.
        loader: Validation loader.
        cfg: Project configuration (`eval_batches`).
        info: Distributed environment description.
        autocast: Zero-argument callable returning an autocast context.
        desc: Progress-bar label.
        position: Terminal row of the progress bar.
        leave: Whether the finished bar stays on screen.
        collect: Optional callback `(cpu_batch, cpu_outputs)` run on every
            rank for each batch (used by `infer.py` to store predictions).

    Returns:
        The mean loss/metrics and `(cpu_batch, cpu_outputs)` of the first
        batch (kept on every rank for sample generation).
    """
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    total = torch.zeros((), device=info.device)
    first = None
    count = len(loader)
    if cfg.eval_batches:
        count = min(count, cfg.eval_batches)
    for i, batch in enumerate(progress.iterate(
            loader, count, desc, cfg.progress and info.is_main, position,
            leave)):
        if i >= count:
            break
        on_device = to_device(batch, info.device)
        with autocast():
            out = model(**on_device)
        weight = float(batch_size_of(batch))
        values = {"loss": out["loss"], **out.get("metrics", {})}
        for key, value in values.items():
            sums[key] = (sums.get(key, torch.zeros((), device=info.device))
                         + value.detach().float() * weight)
        total += weight
        if first is None or collect is not None:
            cpu_out = to_cpu({k: v for k, v in out.items()
                              if torch.is_tensor(v)})
            if first is None:  # Kept on EVERY rank: generation is collective.
                first = (to_cpu(batch), cpu_out)
            if collect is not None:
                collect(to_cpu(batch), cpu_out)
    keys = sorted(sums)
    packed = (torch.stack([sums[k] for k in keys] + [total]) if keys
              else total.view(1))
    dist_utils.all_reduce_sum(packed)
    model.train()
    metrics = {k: (packed[i] / packed[-1]).item() for i, k in enumerate(keys)}
    return metrics, first


def make_samples(
    model: nn.Module,
    first: Optional[tuple[Any, Any]],
    cfg: config.Config,
    info: dist_utils.DistInfo,
    autocast: Callable[[], Any],
) -> dict[str, Any]:
    """Builds the W&B media for one evaluation or sample step.

    `data.log_samples` (inputs/labels/predictions) runs on rank 0 only.
    `data.generate_samples` (optional) runs on EVERY rank because a forward
    through an FSDP model is a collective; only rank 0's result is kept.

    Args:
        model: The wrapped model.
        first: `(cpu_batch, cpu_outputs)` from `evaluate`, or None.
        cfg: Project configuration (`num_samples`).
        info: Distributed environment description.
        autocast: Zero-argument callable returning an autocast context.

    Returns:
        Dict of W&B media; empty off rank 0 or without hooks.
    """
    out: dict[str, Any] = {}
    if first is None:
        return out
    # Sampling must not consume the training RNG, or a run that logs samples
    # would diverge from one that does not (and from its own resume).
    with torch.random.fork_rng(devices=_cuda_devices()):
        return _make_samples(model, first, cfg, info, autocast)


def _cuda_devices() -> list[int]:
    """Returns the CUDA device ids whose RNG must be protected.

    Returns:
        All visible CUDA devices, or an empty list on CPU.
    """
    return list(range(torch.cuda.device_count()))


def _make_samples(
    model: nn.Module,
    first: tuple[Any, Any],
    cfg: config.Config,
    info: dist_utils.DistInfo,
    autocast: Callable[[], Any],
) -> dict[str, Any]:
    """Runs the sample hooks (see `make_samples`).

    Args:
        model: The wrapped model.
        first: `(cpu_batch, cpu_outputs)` from `evaluate`.
        cfg: Project configuration (`num_samples`).
        info: Distributed environment description.
        autocast: Zero-argument callable returning an autocast context.

    Returns:
        Dict of W&B media; empty off rank 0 or without hooks.
    """
    out: dict[str, Any] = {}
    if info.is_main and hasattr(data_mod, "log_samples"):
        out.update(data_mod.log_samples(first[0], first[1], cfg.num_samples)
                   or {})
    if hasattr(data_mod, "generate_samples"):
        model.eval()
        with torch.no_grad(), autocast():
            generated = data_mod.generate_samples(
                model, first[0], cfg.num_samples, info.device)
        model.train()
        if info.is_main:
            out.update(generated or {})
    return out


def checkpoint_root(cfg: config.Config) -> str:
    """Returns the directory holding this run's checkpoints.

    Args:
        cfg: Project configuration.

    Returns:
        `<out_dir>/<run_name>/checkpoints`.
    """
    return os.path.join(cfg.out_dir, cfg.run_name, "checkpoints")


def find_latest_checkpoint(cfg: config.Config) -> Optional[str]:
    """Finds the newest complete checkpoint of this run.

    A checkpoint is complete once its `COMPLETE` marker exists; the marker is
    written last, so an interrupted save is never resumed from.

    Args:
        cfg: Project configuration.

    Returns:
        The checkpoint directory, or None if there is none.
    """
    done = sorted(glob.glob(
        os.path.join(checkpoint_root(cfg), "step_*", "COMPLETE")))
    return os.path.dirname(done[-1]) if done else None


def _rng_state() -> dict[str, Any]:
    """Captures every random-number generator this process uses.

    Returns:
        Python, NumPy, torch CPU and (if present) CUDA generator states.
    """
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None)}


def _restore_rng(state: dict[str, Any]) -> None:
    """Restores the generators captured by `_rng_state`.

    Args:
        state: Dict returned by `_rng_state`.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    state: dict[str, Any],
    cfg: config.Config,
    info: dist_utils.DistInfo,
) -> str:
    """Saves model, optimizer and trainer state (all ranks must call).

    Uses `torch.distributed.checkpoint`, so the same directory loads under
    DDP, FSDP2 or a different world size.

    Args:
        model: The wrapped model.
        optimizer: The optimizer.
        scheduler: The LR scheduler.
        scaler: The fp16 `GradScaler`, or None.
        state: Dict with `step`, `micro` and `best`.
        cfg: Project configuration.
        info: Distributed environment description.

    Returns:
        The checkpoint directory.
    """
    path = os.path.join(checkpoint_root(cfg), f"step_{state['step']:09d}")
    model_sd, optim_sd = dcp_state.get_state_dict(model, optimizer)
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=path)
    # Per-rank RNG state makes a resumed run continue exactly (dropout,
    # augmentation, sampling) instead of merely "close".
    os.makedirs(path, exist_ok=True)
    torch.save(_rng_state(), os.path.join(path, f"rng_rank{info.rank}.pt"))
    if info.is_main:
        torch.save({**state, "sched": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler else None,
                    "cfg": cfg.to_dict()},
                   os.path.join(path, "trainer_state.pt"))
        open(os.path.join(path, "COMPLETE"), "w").close()  # Written last.
        stale = sorted(glob.glob(
            os.path.join(checkpoint_root(cfg), "step_*")))[:-cfg.keep_last]
        for directory in stale:
            shutil.rmtree(directory, ignore_errors=True)
    dist_utils.barrier()
    return path


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    rank: int = 0,
) -> dict[str, Any]:
    """Restores a checkpoint into the given objects (all ranks must call).

    Args:
        path: Checkpoint directory.
        model: The wrapped model.
        optimizer: The optimizer.
        scheduler: The LR scheduler.
        scaler: The fp16 `GradScaler`, or None.
        rank: This process's rank, used to find its RNG file. The RNG state
            is restored only if the file exists (same world size as when the
            checkpoint was written).

    Returns:
        Dict with the restored `step`, `micro`, `best` and the partial
        logging window (`running`, `running_steps`).
    """
    model_sd, optim_sd = dcp_state.get_state_dict(model, optimizer)
    state = {"model": model_sd, "optim": optim_sd}
    dcp.load(state, checkpoint_id=path)
    dcp_state.set_state_dict(
        model, optimizer, model_state_dict=state["model"],
        optim_state_dict=state["optim"])
    trainer_state = torch.load(
        os.path.join(path, "trainer_state.pt"), map_location="cpu",
        weights_only=False)
    scheduler.load_state_dict(trainer_state["sched"])
    if scaler and trainer_state["scaler"]:
        scaler.load_state_dict(trainer_state["scaler"])
    rng_path = os.path.join(path, f"rng_rank{rank}.pt")
    if os.path.exists(rng_path):
        _restore_rng(torch.load(rng_path, map_location="cpu",
                                weights_only=False))
    return {k: trainer_state[k] for k in
            ("step", "micro", "best", "running", "running_steps")
            if k in trainer_state}


def export_final(
    model: nn.Module, cfg: config.Config, info: dist_utils.DistInfo
) -> str:
    """Writes consolidated single-file weights (all ranks must call).

    Args:
        model: The wrapped model.
        cfg: Project configuration.
        info: Distributed environment description.

    Returns:
        Path of `final_model.pt`.
    """
    options = dcp_state.StateDictOptions(full_state_dict=True,
                                         cpu_offload=True)
    state_dict = dcp_state.get_model_state_dict(model, options=options)
    path = os.path.join(cfg.out_dir, cfg.run_name, "final_model.pt")
    if info.is_main:
        torch.save(state_dict, path)
    dist_utils.barrier()
    return path


def estimate_forward_flops(
    model: nn.Module, loader: torch_data.DataLoader
) -> Optional[float]:
    """Counts forward FLOPs for one sample (best effort).

    Args:
        model: The unwrapped model.
        loader: A loader to draw one batch from.

    Returns:
        FLOPs for a single sample, or None if counting fails.
    """
    try:
        from torch.utils import flop_counter  # pylint: disable=C0415

        batch = next(iter(loader))
        probe = {k: v[:1] for k, v in batch.items() if torch.is_tensor(v)}
        with flop_counter.FlopCounterMode(display=False) as counter:
            with torch.no_grad():
                model(**probe)
        return counter.get_total_flops()
    except Exception:  # pylint: disable=broad-except
        return None  # FLOP counting is informational only.


class Trainer:
    """Owns the training objects and runs the optimisation loop.

    Attributes:
        cfg: Project configuration.
        info: Distributed environment description.
        logger: W&B logger.
        model: Wrapped model (DDP/FSDP2/bare), used for state dicts.
        forward: `model`, or its `torch.compile` version, used to run forward.
        optimizer: The AdamW optimizer.
        scheduler: Warm-up + decay scheduler.
        scaler: fp16 `GradScaler`, or None.
        train_loader: Training loader.
        val_loader: Validation loader.
        state: Dict with `step` (optimizer steps done), `micro` (micro-batches
            consumed) and `best` (best validation loss).
        last_eval: Metrics of the most recent evaluation.
    """

    def __init__(
        self,
        cfg: config.Config,
        info: dist_utils.DistInfo,
        logger: wandb_logging.WandbLogger,
        resume_path: Optional[str],
    ) -> None:
        """Builds data, model, optimizer and restores a checkpoint if given.

        Args:
            cfg: Project configuration.
            info: Distributed environment description.
            logger: W&B logger.
            resume_path: Checkpoint directory to resume from, or None.

        Raises:
            ValueError: If flash attention is requested with fp32 on CUDA,
                where the flash kernels are unavailable.
        """
        self.cfg, self.info, self.logger = cfg, info, logger
        if (cfg.use_flash_attention and cfg.precision == "fp32"
                and info.device.type == "cuda"):
            raise ValueError(
                "Flash attention needs bf16/fp16 on CUDA: use --precision "
                "bf16 or --use_flash_attention false.")
        if cfg.precision == "fp16" and info.device.type == "cpu":
            cfg.precision = "bf16"  # fp16 autocast is not useful on CPU.

        train_ds, val_ds = data_mod.build_datasets(cfg)
        self.train_loader, self.train_sampler = make_loader(
            train_ds, cfg, info, train=True)
        self.val_loader, _ = make_loader(val_ds, cfg, info, train=False)
        if hasattr(data_mod, "dataset_summary"):
            logger.log_dataset_summary(data_mod.dataset_summary(
                train_ds, val_ds))

        raw = model_mod.build_model(cfg)
        flops = (estimate_forward_flops(raw, self.train_loader)
                 if info.is_main else None)
        logger.log_model_overview(raw, flops)
        self.model = dist_utils.wrap_model(raw, cfg, info)
        self.forward = (torch.compile(self.model) if cfg.compile
                        else self.model)
        logger.watch(getattr(self.model, "module", self.model))
        logger.attach_activation_hooks(raw)

        self.optimizer = build_optimizer(self.model, cfg, info.device)
        self.scheduler = build_scheduler(self.optimizer, cfg)
        use_scaler = cfg.precision == "fp16" and info.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        self._running: dict[str, torch.Tensor] = {}
        self._running_steps = 0  # optimizer steps summed in `_running`
        self.state: dict[str, Any] = {"step": 0, "micro": 0,
                                      "best": float("inf")}
        if resume_path:
            self.state = load_checkpoint(
                resume_path, self.model, self.optimizer, self.scheduler,
                self.scaler, info.rank)
            if info.is_main:
                progress.write(
                    f"[resume] {resume_path} @ step {self.state['step']}")
        logger.truncate_metrics(self.state["step"] if resume_path else -1)
        if resume_path:
            self._running = {k: torch.tensor(v) for k, v in
                             self.state.pop("running", {}).items()}
            self._running_steps = self.state.pop("running_steps", 0)
        self.steps_per_epoch = max(1, len(self.train_loader) // cfg.grad_accum)
        self.batches = batches_forever(
            self.train_loader, self.train_sampler, self.state["micro"])
        self.last_eval: dict[str, float] = {}
        self._postfix: dict[str, str] = {}
        self._bad_steps = 0
        self.model.train()

    def _autocast(self) -> Any:
        """Returns the autocast context matching the precision and strategy.

        FSDP2 casts parameters itself through its `MixedPrecisionPolicy`, so
        autocast is disabled there.

        Returns:
            A `torch.autocast` context manager.
        """
        dtype = dist_utils.amp_dtype(self.cfg.precision)
        if dtype is None or self.cfg.strategy == "fsdp":
            return torch.autocast(self.info.device.type, enabled=False)
        return torch.autocast(self.info.device.type, dtype=dtype)

    def _sync_context(self, last_micro: bool) -> Any:
        """Returns the context that skips gradient sync on early micro-steps.

        Args:
            last_micro: Whether this is the last micro-batch of the step.

        Returns:
            A context manager (`no_sync` for DDP, a no-op otherwise).
        """
        noop = torch.autocast(self.info.device.type, enabled=False)
        if self.cfg.grad_accum == 1:
            return noop
        if self.cfg.strategy == "fsdp":
            self.model.set_requires_gradient_sync(last_micro)
            return noop
        if self.info.distributed and not last_micro:
            return self.model.no_sync()
        return noop

    def _accumulate(self, hist_step: bool) -> tuple[float, dict[str, Any]]:
        """Runs forward/backward over the micro-batches of one optimizer step.

        Args:
            hist_step: Whether activations are captured on this step.

        Returns:
            Seconds spent waiting for data and the last micro-batch (on
            device), which is reused for training-time sample logging.
        """
        cfg = self.cfg
        data_time, batch = 0.0, {}
        for micro in range(cfg.grad_accum):
            start = time.perf_counter()
            _, cpu_batch = next(self.batches)
            batch = to_device(cpu_batch, self.info.device)
            data_time += time.perf_counter() - start
            with self._sync_context(micro == cfg.grad_accum - 1):
                with self._autocast():
                    out = self.forward(**batch)
                    loss = out["loss"] / cfg.grad_accum
                (self.scaler.scale(loss) if self.scaler else loss).backward()
            self.state["micro"] += 1
            values = {"loss": out["loss"], **out.get("metrics", {})}
            for key, value in values.items():
                self._running[key] = (self._running.get(key, 0)
                                      + value.detach().float()
                                      / cfg.grad_accum)
            if hist_step and micro == 0:
                self.logger.log_activations(self.state["step"])
        self._running_steps += 1
        return data_time, batch

    def _update(self, log_step: bool, hist_step: bool) -> Optional[float]:
        """Clips gradients and applies the optimizer step (or skips it).

        Args:
            log_step: Whether the pre-clip gradient norm is needed.
            hist_step: Whether per-layer statistics are logged.

        Returns:
            The pre-clip gradient norm if `log_step`, else None.

        Raises:
            RuntimeError: After 10 consecutive non-finite steps.
        """
        cfg = self.cfg
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
        lr_now = self.scheduler.get_last_lr()[0]
        if hist_step or (log_step and self.logger.level >= 2):
            # Collective for FSDP: every rank must call it.
            self.logger.param_stats(self.model, lr_now, self.state["step"],
                                    histograms=hist_step)
        grad_norm = None
        if cfg.grad_clip:
            total = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), cfg.grad_clip)
            if hasattr(total, "full_tensor"):  # DTensor under FSDP2.
                total = total.full_tensor()
            finite = bool(torch.isfinite(total))
            grad_norm = float(total) if log_step else None
        else:
            finite = True
        if finite:
            if self.scaler:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self._bad_steps = 0
        else:  # Skip the update instead of poisoning the weights.
            self._bad_steps += 1
            if self.scaler:
                self.scaler.update()
            self.logger.alert(
                "non-finite gradient",
                f"step {self.state['step']}: skipped update "
                f"({self._bad_steps} in a row)")
            if self._bad_steps >= 10:
                raise RuntimeError("10 consecutive non-finite steps; aborting")
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        return grad_norm

    def _log_step(
        self, started: float, data_time: float, grad_norm: Optional[float]
    ) -> bool:
        """Logs scalars and handles a pending stop request.

        Args:
            started: `perf_counter` timestamp at the start of the step.
            data_time: Seconds spent waiting for data.
            grad_norm: Pre-clip gradient norm, if computed.

        Returns:
            True if training must stop now (SIGTERM; a checkpoint was saved).
        """
        cfg, info, state = self.cfg, self.info, self.state
        if info.device.type == "cuda":
            torch.cuda.synchronize()
        step_time = time.perf_counter() - started
        # Mean over the optimizer steps since the last log (not their sum).
        means = {k: float(v) / max(1, self._running_steps)
                 for k, v in self._running.items()}
        self._running, self._running_steps = {}, 0
        self.logger.rank_timing(step_time, state["step"])
        self.logger.log_train(
            state["step"], means,
            [g["lr"] for g in self.optimizer.param_groups],
            cfg.batch_size * cfg.grad_accum * info.world_size / step_time,
            data_time, step_time, grad_norm,
            self.scaler.get_scale() if self.scaler else None,
            state["step"] / self.steps_per_epoch)
        if info.is_main and state["step"] % (cfg.log_every * 10) == 0:
            progress.write(f"step {state['step']}/{cfg.max_steps} "
                           f"loss {means['loss']:.4f} "
                           f"{step_time * 1000:.0f}ms")
        self._postfix = {"loss": f"{means['loss']:.4f}",
                         "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}"}
        stop = torch.tensor([float(_STOP_REQUESTED["flag"])],
                            device=info.device)
        if info.distributed:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item() > 0:
            self.checkpoint()
            self.logger.alert("preempted",
                              f"checkpoint saved at step {state['step']}")
            print("[sigterm] checkpointed, exiting")
            return True
        return False

    def checkpoint(self) -> str:
        """Saves a checkpoint of the current state (all ranks must call).

        Returns:
            The checkpoint directory.
        """
        # The partly filled logging window is saved too, so the first logged
        # value after a resume averages the same steps as an uninterrupted run.
        state = {**self.state,
                 "running": {k: float(v) for k, v in self._running.items()},
                 "running_steps": self._running_steps}
        return save_checkpoint(
            self.model, self.optimizer, self.scheduler, self.scaler,
            state, self.cfg, self.info)

    def _evaluate_and_sample(self, last_batch: dict[str, Any]) -> None:
        """Runs evaluation or training-time sampling when due.

        Args:
            last_batch: Last on-device micro-batch of the step, used for
                training-time samples.
        """
        cfg, info, state = self.cfg, self.info, self.state
        step = state["step"]
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            self.last_eval, first = evaluate(
                self.forward, self.val_loader, cfg, info, self._autocast)
            samples = make_samples(
                self.model, first, cfg, info, self._autocast)
            self.logger.log_eval(step, self.last_eval, samples)
            if info.is_main:
                progress.write(f"[eval] step {step}: " + " ".join(
                    f"{k}={v:.4f}" for k, v in self.last_eval.items()))
            if self.last_eval["loss"] < state["best"]:
                state["best"] = self.last_eval["loss"]
                self.logger.summary({"best/val_loss": state["best"],
                                     "best/step": step})
        elif (self.logger.level >= 2 and step % cfg.sample_every == 0
              and hasattr(data_mod, "log_samples")):
            # EVERY rank runs this forward: under FSDP a forward is a
            # collective, so a rank-0-only forward would deadlock.
            self.model.eval()
            with (torch.no_grad(), self._autocast(),
                  torch.random.fork_rng(devices=_cuda_devices())):
                probe = {k: v[:cfg.num_samples] for k, v in last_batch.items()
                         if torch.is_tensor(v)}
                out = self.forward(**probe)
            self.model.train()
            if info.is_main:
                self.logger.log_train_samples(step, data_mod.log_samples(
                    to_cpu(probe),
                    to_cpu({k: v for k, v in out.items()
                            if torch.is_tensor(v)}),
                    cfg.num_samples))

    def fit(self) -> None:
        """Runs the optimisation loop until `max_steps` or a stop request."""
        cfg, info, state = self.cfg, self.info, self.state
        if info.is_main:
            print(f"world={info.world_size} device={info.device} "
                  f"strategy={cfg.strategy} flash={cfg.use_flash_attention} "
                  f"global_batch="
                  f"{cfg.batch_size * cfg.grad_accum * info.world_size} "
                  f"steps={cfg.max_steps}")
        if state["step"] == 0 and info.is_main and hasattr(
                data_mod, "log_samples"):
            raw_batch = to_cpu(next(iter(self.train_loader)))
            self.logger.log_train_samples(
                0, data_mod.log_samples(raw_batch, None, cfg.num_samples))
        show = cfg.progress and info.is_main
        spe = self.steps_per_epoch
        epochs = math.ceil(cfg.max_steps / spe)
        epoch_bar = progress.make_bar(
            epochs, "epoch", show, position=0, initial=state["step"] // spe,
            unit="epoch")
        step_bar = progress.make_bar(
            spe, "train", show, position=1, leave=False,
            initial=state["step"] % spe, unit="step")
        try:
            self._loop(epoch_bar, step_bar)
        finally:
            step_bar.close()
            epoch_bar.close()

    def _loop(self, epoch_bar: Any, step_bar: Any) -> None:
        """Runs optimizer steps, advancing the epoch and step bars.

        Args:
            epoch_bar: Bar counting epochs.
            step_bar: Bar counting optimizer steps inside the epoch.
        """
        cfg, info, state = self.cfg, self.info, self.state
        while state["step"] < cfg.max_steps:
            started = time.perf_counter()
            hist_step = (state["step"] % cfg.hist_every == 0
                         and self.logger.level >= 2)
            log_step = state["step"] % cfg.log_every == 0
            if hist_step:
                self.logger.capture(True)
            data_time, last_batch = self._accumulate(hist_step)
            grad_norm = self._update(log_step, hist_step)
            state["step"] += 1
            step_bar.update(1)
            step_bar.set_postfix(**self._postfix)
            if state["step"] % self.steps_per_epoch == 0:
                epoch_bar.update(1)
                step_bar.reset(total=self.steps_per_epoch)
            if log_step or state["step"] == cfg.max_steps:
                if self._log_step(started, data_time, grad_norm):
                    return
            self._evaluate_and_sample(last_batch)
            if (state["step"] % cfg.save_every == 0
                    or state["step"] == cfg.max_steps):
                path = self.checkpoint()
                if info.is_main:
                    self.logger.log_checkpoint_artifact(
                        path, state["step"], self.last_eval,
                        [f"step-{state['step']}"])
            if cfg.stop_after and state["step"] >= cfg.stop_after:
                if state["step"] % cfg.save_every != 0:
                    self.checkpoint()
                progress.write(f"[stop_after] stopped at step "
                               f"{state['step']}")
                return


def resolve_resume(cfg: config.Config) -> Optional[str]:
    """Decides which checkpoint, if any, to resume from.

    Args:
        cfg: Project configuration (`resume`).

    Returns:
        A checkpoint directory or None for a fresh start.
    """
    if cfg.resume == "auto":
        return find_latest_checkpoint(cfg)
    if cfg.resume == "none":
        return None
    return cfg.resume


def main(argv: Optional[list[str]] = None) -> None:
    """Parses flags, runs training, and always cleans up.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.

    Raises:
        BaseException: Re-raised after logging a crash alert.
    """
    cfg = config.parse_config(argv)
    info = dist_utils.setup_distributed()
    signal.signal(signal.SIGTERM, _on_sigterm)
    dist_utils.seed_everything(cfg.seed)  # Identical init on every rank.
    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Decide resume BEFORE wandb.init so a resumed job reuses the run id.
    resume_path = resolve_resume(cfg)
    id_file = os.path.join(run_dir, "wandb_run_id.txt")
    run_id = None
    if resume_path and os.path.exists(id_file):
        with open(id_file) as handle:
            run_id = handle.read().strip()
    logger = wandb_logging.WandbLogger(cfg, info, run_dir, resume_id=run_id)
    if info.is_main and logger.run_id:
        with open(id_file, "w") as handle:
            handle.write(logger.run_id)

    try:
        trainer = Trainer(cfg, info, logger, resume_path)
        trainer.fit()
        if trainer.state["step"] >= cfg.max_steps:
            final = export_final(trainer.model, cfg, info)
            if info.is_main:
                logger.log_final_model(final, trainer.last_eval)
            logger.summary({f"final/{k}": v
                            for k, v in trainer.last_eval.items()})
        logger.finish(0)
    except BaseException:
        traceback.print_exc()
        logger.alert("run crashed", traceback.format_exc()[-500:])
        logger.finish(1)
        raise
    finally:
        dist_utils.cleanup()


if __name__ == "__main__":
    main(sys.argv[1:])
