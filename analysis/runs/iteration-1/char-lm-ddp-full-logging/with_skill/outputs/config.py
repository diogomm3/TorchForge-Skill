"""Single source of truth for every knob in the project.

Why a flat dataclass: every field automatically becomes a CLI flag
(`--lr 1e-3`, `--no-compile`), the whole thing is dumped to W&B as the run
config, and it is trivially picklable for multiprocessing / checkpoints.
Model- or data-specific settings that do not deserve a top-level field go in
`model_args` / `data_args` (JSON strings), so this file never needs editing
just because the architecture changed.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import MISSING, asdict, dataclass, fields


@dataclass
class Config:
    # ---- run bookkeeping -------------------------------------------------
    run_name: str = "charlm"
    out_dir: str = "runs"              # checkpoints land in <out_dir>/<run_name>/
    seed: int = 42

    # ---- model / data (project-specific extras go in the JSON strings) ----
    model_name: str = "chargpt"
    model_args: str = '{"ctx": 256, "d_model": 256, "n_layer": 6, "n_head": 8}'             # JSON dict forwarded to build_model()
    data_dir: str = "."
    data_args: str = '{"file": "input.txt", "ctx": 256}'              # JSON dict forwarded to build_datasets()
    num_workers: int = 4
    prefetch_factor: int = 2

    # ---- optimisation -----------------------------------------------------
    batch_size: int = 64               # PER-GPU micro-batch size
    grad_accum: int = 1                # global batch = batch_size * grad_accum * world_size
    max_steps: int = 5000              # optimizer steps
    lr: float = 1e-3
    min_lr_ratio: float = 0.1          # final lr = lr * min_lr_ratio
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 100
    schedule: str = "cosine"           # cosine | linear | constant
    grad_clip: float = 1.0             # 0 disables
    precision: str = "bf16"            # bf16 | fp16 | fp32
    compile: bool = False              # torch.compile (turn off when using activation hooks)

    # ---- distributed ------------------------------------------------------
    strategy: str = "ddp"              # ddp | fsdp (FSDP2 / fully_shard)
    find_unused_parameters: bool = False   # only if smoke_test reports params with no grad

    # ---- eval + checkpointing --------------------------------------------
    eval_every: int = 200
    eval_batches: int = 0              # 0 = full validation set
    save_every: int = 500
    keep_last: int = 2
    resume: str = "auto"               # auto | none | <path to checkpoint dir>

    # ---- Weights & Biases -------------------------------------------------
    wandb_mode: str = "online"         # online | offline | disabled
    wandb_project: str = "charlm-test"
    wandb_entity: str = ""
    wandb_group: str = ""
    wandb_tags: str = ""               # comma separated
    wandb_level: str = "full"          # minimal | standard | full  ("full" = everything)
    log_every: int = 10                # scalar metrics
    hist_every: int = 250              # histograms + per-layer stats + activations
    sample_every: int = 500            # prediction tables / media (also logged at every eval)
    num_samples: int = 16              # rows/images per sample table
    watch_graph: bool = True           # wandb.watch(..., log_graph=True)
    log_activations: bool = True       # forward hooks -> activation stats/histograms
    max_tracked_layers: int = 400      # cap on per-parameter scalar series
    max_hist_tensors: int = 48         # cap on weight/grad/activation histograms per log step
    log_checkpoint_artifacts: bool = True
    log_code: bool = True

    # ------------------------------------------------------------------
    def model_kwargs(self) -> dict:
        return json.loads(self.model_args or "{}")

    def data_kwargs(self) -> dict:
        return json.loads(self.data_args or "{}")

    def to_dict(self) -> dict:
        return asdict(self)


def _bool(v: str) -> bool:
    return str(v).lower() in ("1", "true", "yes", "y")


def parse_config(argv=None) -> Config:
    """CLI -> Config.  `--config file.json|yaml` loads defaults, flags override."""
    p = argparse.ArgumentParser(description="distributed training")
    p.add_argument("--config", type=str, default=None, help="json/yaml file with defaults")
    for f in fields(Config):
        default = f.default if f.default is not MISSING else None
        if f.type in (bool, "bool"):
            p.add_argument(f"--{f.name}", type=_bool, default=None, metavar="BOOL")
        else:
            typ = {"int": int, "float": float, "str": str}[f.type if isinstance(f.type, str) else f.type.__name__]
            p.add_argument(f"--{f.name}", type=typ, default=None)
    ns = p.parse_args(argv)

    values = {}
    if ns.config:
        text = open(ns.config).read()
        if ns.config.endswith((".yaml", ".yml")):
            import yaml
            values.update(yaml.safe_load(text))
        else:
            values.update(json.loads(text))
    for f in fields(Config):
        v = getattr(ns, f.name)
        if v is not None:
            values[f.name] = v
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    cfg = Config(**values)
    assert cfg.strategy in ("ddp", "fsdp"), cfg.strategy
    assert cfg.precision in ("bf16", "fp16", "fp32"), cfg.precision
    assert cfg.wandb_level in ("minimal", "standard", "full"), cfg.wandb_level
    return cfg
