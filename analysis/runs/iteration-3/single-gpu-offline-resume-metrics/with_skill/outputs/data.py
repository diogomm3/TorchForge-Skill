"""Datasets and W&B sample hooks. Replace the bodies, keep the signatures.

DATA CONTRACT
    `build_datasets(cfg) -> (train_ds, val_ds)`
        Map-style torch `Dataset`s (they have `__len__`). Each item is a dict
        of tensors whose keys match the model's `forward` keyword arguments.
        The default collate stacks them. Define a module-level `collate_fn`
        to override it (optional).

    `log_samples(batch, outputs, n) -> dict`   (optional, strongly advised)
        Returns `{name: wandb media or wandb.Table}` that makes samples
        inspectable in W&B. `batch` is the CPU batch dict; `outputs` is the
        model's output dict on CPU, or None when called on raw training data
        before any prediction exists (step 0).

    `generate_samples(model, batch, n, device) -> dict`   (optional)
        Required in spirit for language models, seq2seq, VAEs and diffusion,
        where teacher-forced predictions say little and real generations
        matter. `model` is the wrapped (DDP/FSDP) module in eval mode under
        `torch.no_grad()`: call ONLY `model(**inputs)` and never custom methods
        such as `model.generate`, which would bypass the wrapper. It executes
        on EVERY rank (an FSDP forward is collective); only rank 0's return
        value is logged. Keep it short (<= ~64 new tokens, n <= 8 prompts).

    `predictions(batch, outputs) -> list[dict]`   (optional)
        Used by `infer.py`: one JSON-serialisable dict per example in the CPU
        `batch` (for example the label, the predicted class and its score).
        Written to `inference/predictions.jsonl`.

    `dataset_summary(train_ds, val_ds) -> dict`   (optional)
        Small JSON-able dict (sizes, class balance, vocabulary size, ...)
        stored in the W&B summary.

Streaming / `IterableDataset` data does not fit the `DistributedSampler` path;
see references/model_types.md ("Large streaming datasets") before using it.

External libraries may be used here only to READ data files (for example PIL
for images, pandas for CSV). Datasets, transforms and tokenizers that bring
model weights or pre-trained components are not allowed.
"""

import csv
import os
from typing import Any, Optional

import torch
from torch.utils import data as torch_data

FEATURES = [f"f{i}" for i in range(1, 9)]


class CsvDataset(torch_data.Dataset):
    """Standardised rows of data.csv for one split.

    The split is a fixed-seed permutation (identical on every rank and every
    run); standardisation uses TRAIN statistics only.

    Attributes:
        x: Float features, shape (n, 8).
        y: Integer labels, shape (n,).
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Stores tensors.

        Args:
            x: Standardised features.
            y: Labels.
        """
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[index], "y": self.y[index]}


def _synthetic(n: int = 1000) -> tuple[torch.Tensor, torch.Tensor]:
    """Makes blob data shaped like data.csv.

    Args:
        n: Number of rows.

    Returns:
        Features (n, 8) and labels (n,).
    """
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 3, (n,), generator=g)
    centers = torch.randn(3, 8, generator=g) * 2
    return centers[y] + torch.randn(n, 8, generator=g), y


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the training and validation datasets from the CSV.

    Args:
        cfg: The project `Config`; `data_args` accepts `csv` (path, default
            `data.csv`), `val_fraction` (default 0.2) and `synthetic`.

    Returns:
        A `(train_ds, val_ds)` tuple.
    """
    kw = cfg.data_kwargs()
    if kw.get("synthetic"):
        x, y = _synthetic()
    else:
        path = kw.get("csv", "data.csv")
        if not os.path.isabs(path) and not os.path.exists(path):
            path = os.path.join(os.path.dirname(__file__), path)
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        x = torch.tensor([[float(r[k]) for k in FEATURES] for r in rows])
        y = torch.tensor([int(r["label"]) for r in rows])
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    n_val = int(len(y) * float(kw.get("val_fraction", 0.2)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    mean = x[train_idx].mean(0)
    std = x[train_idx].std(0).clamp_min(1e-6)
    x = (x - mean) / std
    return (CsvDataset(x[train_idx], y[train_idx]),
            CsvDataset(x[val_idx], y[val_idx]))


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds a W&B table of inputs, labels and predictions.

    Args:
        batch: CPU batch dict with keys `x` and `y`.
        outputs: CPU model outputs with `logits`, or None before any
            prediction exists.
        n: Maximum number of rows.

    Returns:
        A dict with one `wandb.Table` under the key `samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    table = wandb.Table(columns=["idx", "label", "pred", "x[:4]"])
    pred = outputs["logits"].argmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["y"]))):
        head = [round(v, 2) for v in batch["x"][i][:4].tolist()]
        table.add_data(i, int(batch["y"][i]),
                       int(pred[i]) if pred is not None else -1, str(head))
    return {"samples": table}


def dataset_summary(
    train_ds: CsvDataset, val_ds: CsvDataset
) -> dict[str, int]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes and the number of classes.
    """
    return {"train_size": len(train_ds), "val_size": len(val_ds),
            "num_classes": int(max(train_ds.y.max(), val_ds.y.max())) + 1}


def predictions(
    batch: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]
) -> list[dict[str, Any]]:
    """Turns one batch of model outputs into per-example records.

    Args:
        batch: CPU batch dict with the labels.
        outputs: CPU model outputs containing `logits`.

    Returns:
        One dict per example with the true label, prediction and confidence.
    """
    probs = torch.softmax(outputs["logits"].float(), dim=-1)
    confidence, predicted = probs.max(dim=-1)
    return [{"label": int(y), "pred": int(p), "confidence": float(c)}
            for y, p, c in zip(batch["y"], predicted, confidence)]
