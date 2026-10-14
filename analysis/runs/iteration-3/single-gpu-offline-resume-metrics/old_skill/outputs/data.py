"""CSV dataset (features f1..f8, class label) and W&B sample hooks.

DATA CONTRACT
    `build_datasets(cfg) -> (train_ds, val_ds)`: map-style datasets whose
    items are `{"x": float[8], "y": long}`. The split is a seeded random
    permutation (80/20 by default). Features are standardised with TRAIN
    statistics only; they are saved to `<out_dir>/<run_name>/norm_stats.json`
    so `predict.py` can apply the same transform.

`data_args` keys: `csv` (path, default `data.csv`), `val_frac` (0.2),
`split_seed` (0).
"""

import json
import os
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils import data as torch_data

FEATURES = [f"f{i}" for i in range(1, 9)]
LABEL = "label"


class TabularDataset(torch_data.Dataset):
    """In-memory standardised tabular dataset.

    Attributes:
        x: Float features, shape (n, 8).
        y: Long labels, shape (n,).
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Stores the tensors.

        Args:
            x: Standardised features.
            y: Integer labels.
        """
        self.x, self.y = x, y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[index], "y": self.y[index]}


def load_frame(path: str) -> pd.DataFrame:
    """Reads and validates the CSV.

    Args:
        path: CSV path.

    Returns:
        The data frame with the 8 features and the label.

    Raises:
        ValueError: If columns are missing or values are not finite.
    """
    frame = pd.read_csv(path)
    missing = [c for c in FEATURES + [LABEL] if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite feature values")
    return frame


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the standardised training and validation datasets.

    Args:
        cfg: The project `Config`; uses `data_args`, `out_dir`, `run_name`.

    Returns:
        A `(train_ds, val_ds)` tuple.
    """
    args = cfg.data_kwargs()
    frame = load_frame(args.get("csv", "data.csv"))
    x = torch.tensor(frame[FEATURES].to_numpy(dtype=np.float32))
    y = torch.tensor(frame[LABEL].to_numpy(dtype=np.int64))
    perm = torch.randperm(
        len(y), generator=torch.Generator().manual_seed(
            int(args.get("split_seed", 0))))
    n_val = int(len(y) * float(args.get("val_frac", 0.2)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    mean = x[train_idx].mean(0)
    std = x[train_idx].std(0).clamp_min(1e-6)
    x = (x - mean) / std
    if os.environ.get("RANK", "0") == "0":
        run_dir = os.path.join(cfg.out_dir, cfg.run_name)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "norm_stats.json"), "w") as handle:
            json.dump({"mean": mean.tolist(), "std": std.tolist()}, handle)
    return (TabularDataset(x[train_idx], y[train_idx]),
            TabularDataset(x[val_idx], y[val_idx]))


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds a W&B table of features, labels, predictions and confidence.

    Args:
        batch: CPU batch dict with `x` and `y`.
        outputs: CPU model outputs with `logits`, or None before any
            prediction exists.
        n: Maximum number of rows.

    Returns:
        A dict with one `wandb.Table` under the key `samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    table = wandb.Table(columns=["idx", "label", "pred", "confidence"]
                        + FEATURES)
    probs = outputs["logits"].softmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["y"]))):
        pred, conf = ((int(probs[i].argmax()), float(probs[i].max()))
                      if probs is not None else (-1, 0.0))
        table.add_data(i, int(batch["y"][i]), pred, conf,
                       *[round(v, 3) for v in batch["x"][i].tolist()])
    return {"samples": table}


def dataset_summary(
    train_ds: TabularDataset, val_ds: TabularDataset
) -> dict[str, Any]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes and class counts.
    """
    return {"train_size": len(train_ds), "val_size": len(val_ds),
            "train_class_counts": torch.bincount(train_ds.y).tolist(),
            "val_class_counts": torch.bincount(val_ds.y).tolist()}
