"""Single source of truth for every setting of the project.

Every field of `Config` automatically becomes a command-line flag
(`--lr 1e-3`, `--compile true`), is logged to Weights & Biases as the run
configuration, and is stored in every checkpoint. Model- or data-specific
settings that do not deserve a top-level field go into the JSON strings
`model_args` / `data_args`, so this file never needs editing just because the
architecture changed.

Example:
    >>> cfg = parse_config(["--lr", "1e-3", "--use_flash_attention", "false"])
    >>> cfg.use_flash_attention
    False
"""

import argparse
import dataclasses
import json
from typing import Any, Optional, Sequence


@dataclasses.dataclass
class Config:
    """All hyper-parameters and switches of a training run.

    Attributes:
        run_name: Name of the run; checkpoints go to `<out_dir>/<run_name>/`.
        out_dir: Root directory for all run outputs.
        seed: Global random seed; every rank uses the same value so that the
            model initialisation is identical.
        model_name: Free-form name of the architecture (logged only).
        model_args: JSON object forwarded to `model.build_model`.
        data_dir: Root directory of the dataset.
        data_args: JSON object forwarded to `data.build_datasets`.
        num_workers: DataLoader worker processes per rank.
        prefetch_factor: Batches prefetched per worker.
        batch_size: Per-GPU micro-batch size. The global batch is
            `batch_size * grad_accum * world_size`.
        grad_accum: Micro-batches accumulated per optimizer step.
        max_steps: Total number of optimizer steps.
        lr: Peak learning rate.
        min_lr_ratio: Final learning rate as a fraction of `lr`.
        weight_decay: AdamW weight decay (not applied to biases and norms).
        beta1: AdamW beta1.
        beta2: AdamW beta2.
        warmup_steps: Linear warm-up steps.
        schedule: Decay after warm-up: `cosine`, `linear` or `constant`.
        grad_clip: Maximum gradient norm; 0 disables clipping.
        precision: Compute precision: `bf16`, `fp16` or `fp32`.
        compile: Whether to wrap the model in `torch.compile`.
        use_flash_attention: If True every `attention.Attention` layer uses
            the flash backend of PyTorch SDPA (errors if unsupported); if
            False it uses the explicit reference implementation. Models must
            pass this value to `Attention(use_flash=...)`.
        strategy: Distributed strategy: `ddp` or `fsdp` (FSDP2).
        find_unused_parameters: DDP option; only enable if `smoke_test.py`
            reports parameters without gradients.
        eval_every: Evaluate every this many optimizer steps.
        eval_batches: Validation batches per evaluation; 0 means all.
        save_every: Checkpoint every this many optimizer steps.
        keep_last: Number of periodic checkpoints to keep.
        stop_after: Stop (after saving a checkpoint) at this step without
            changing the LR schedule; 0 disables. Used by `resume_test.py`.
        resume: `auto` (latest checkpoint of this run), `none`, or a path.
        wandb_mode: `online` (automatically falls back to `offline` when
            credentials or network are missing), `offline`, or `disabled`.
        wandb_init_timeout: Seconds to wait for the online `wandb.init`
            before falling back to offline.
        metrics_file: Also write every scalar to `metrics.jsonl` (+ CSV).
        progress: Show tqdm bars (rank 0 only) for epochs, steps, evaluation.
        infer_split: Split used by `infer.py`: `val` or `train`.
        weights: `infer.py` weights file; empty uses `final_model.pt`.
        wandb_project: W&B project name.
        wandb_entity: W&B entity (team/user); empty for the default.
        wandb_group: W&B run group; empty for none.
        wandb_tags: Comma-separated W&B tags.
        wandb_level: `minimal`, `standard` or `full` (everything).
        log_every: Optimizer steps between scalar logs.
        hist_every: Steps between histograms, per-layer statistics and
            activation logging.
        sample_every: Steps between sample tables (also logged at every eval).
        num_samples: Rows or images per sample table.
        watch_graph: Whether `wandb.watch` also logs the model graph.
        log_activations: Whether forward hooks record activation statistics.
        max_tracked_layers: Cap on per-parameter scalar series.
        max_hist_tensors: Cap on histograms per logging step.
        log_checkpoint_artifacts: Upload checkpoints as W&B artifacts.
        log_code: Snapshot the source code into the W&B run.
    """

    # Run bookkeeping.
    run_name: str = "charlm"
    out_dir: str = "runs"
    seed: int = 42

    # Model and data. Project-specific extras live in the JSON strings.
    model_name: str = "char_gpt"
    model_args: str = (
        '{"d_model": 384, "n_layer": 6, "n_head": 6, "ctx": 256, '
        '"dropout": 0.1}')
    data_dir: str = "data"
    data_args: str = '{"ctx": 256}'
    num_workers: int = 4
    prefetch_factor: int = 2

    # Optimisation.
    batch_size: int = 64
    grad_accum: int = 1
    max_steps: int = 5000
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 100
    schedule: str = "cosine"
    grad_clip: float = 1.0
    precision: str = "bf16"
    compile: bool = False

    # Attention implementation (single switch for the whole project).
    use_flash_attention: bool = True

    # Distributed training.
    strategy: str = "ddp"
    find_unused_parameters: bool = False

    # Evaluation and checkpointing.
    eval_every: int = 250
    eval_batches: int = 0
    save_every: int = 500
    keep_last: int = 2
    resume: str = "auto"
    stop_after: int = 0

    # Weights & Biases.
    wandb_mode: str = "online"
    wandb_init_timeout: int = 60
    metrics_file: bool = True
    progress: bool = True
    infer_split: str = "val"
    weights: str = ""
    wandb_project: str = "charlm-test"
    wandb_entity: str = ""
    wandb_group: str = ""
    wandb_tags: str = ""
    wandb_level: str = "full"
    log_every: int = 10
    hist_every: int = 250
    sample_every: int = 500
    num_samples: int = 16
    watch_graph: bool = True
    log_activations: bool = True
    max_tracked_layers: int = 400
    max_hist_tensors: int = 48
    log_checkpoint_artifacts: bool = True
    log_code: bool = True

    def model_kwargs(self) -> dict[str, Any]:
        """Parses `model_args`.

        Returns:
            The decoded JSON object (empty dict if the string is empty).
        """
        return json.loads(self.model_args or "{}")

    def data_kwargs(self) -> dict[str, Any]:
        """Parses `data_args`.

        Returns:
            The decoded JSON object (empty dict if the string is empty).
        """
        return json.loads(self.data_args or "{}")

    def to_dict(self) -> dict[str, Any]:
        """Converts the configuration to a plain dictionary.

        Returns:
            A dict mapping field names to values.
        """
        return dataclasses.asdict(self)


def _parse_bool(text: str) -> bool:
    """Parses a command-line boolean.

    Args:
        text: One of `1/true/yes/y` (case-insensitive) for True; anything else
            is False.

    Returns:
        The parsed boolean.
    """
    return str(text).lower() in ("1", "true", "yes", "y")


def parse_config(argv: Optional[Sequence[str]] = None) -> Config:
    """Builds a `Config` from the command line.

    `--config file.json|yaml` supplies defaults; explicit flags override them.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.

    Returns:
        The validated configuration.

    Raises:
        SystemExit: If a config file contains unknown keys.
        ValueError: If `strategy`, `precision`, `schedule` or `wandb_level`
            has an unsupported value.
    """
    parser = argparse.ArgumentParser(description="Distributed training")
    parser.add_argument("--config", type=str, default=None,
                        help="JSON or YAML file with default values")
    types = {"int": int, "float": float, "str": str, "bool": _parse_bool}
    for field in dataclasses.fields(Config):
        name = (field.type if isinstance(field.type, str)
                else field.type.__name__)
        parser.add_argument(f"--{field.name}", type=types[name], default=None)
    namespace = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if namespace.config:
        with open(namespace.config) as handle:
            text = handle.read()
        if namespace.config.endswith((".yaml", ".yml")):
            import yaml  # pylint: disable=import-outside-toplevel
            values.update(yaml.safe_load(text))
        else:
            values.update(json.loads(text))
    for field in dataclasses.fields(Config):
        value = getattr(namespace, field.name)
        if value is not None:
            values[field.name] = value
    unknown = set(values) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
    cfg = Config(**values)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    """Rejects unsupported option values early.

    Args:
        cfg: The configuration to check.

    Raises:
        ValueError: If an enumerated option has an unsupported value.
    """
    allowed = {
        "strategy": ("ddp", "fsdp"),
        "precision": ("bf16", "fp16", "fp32"),
        "schedule": ("cosine", "linear", "constant"),
        "wandb_level": ("minimal", "standard", "full"),
        "wandb_mode": ("online", "offline", "disabled"),
        "infer_split": ("val", "train"),
    }
    for name, options in allowed.items():
        if getattr(cfg, name) not in options:
            raise ValueError(f"{name}={getattr(cfg, name)!r}; use {options}")
