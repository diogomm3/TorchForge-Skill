"""Sliding-window datasets over sensors.csv (one row per timestep, 6 sensor columns).

Split is by TIME (first `train_frac` of rows = train, remainder = val; val windows may take their
context from the end of train but all val TARGETS lie in the val period). Standardised with
train-period mean/std per sensor. `--data_args '{"synthetic": true}'` gives a generated fallback.
data_args: csv, context, horizon, train_frac, stride, synthetic
"""
import math
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDS(Dataset):
    def __init__(self, series, starts, context, horizon, cols):
        self.s, self.starts, self.c, self.h, self.cols = series, starts, context, horizon, cols

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        a = int(self.starts[i])
        return {"context": self.s[a:a + self.c], "target": self.s[a + self.c:a + self.c + self.h]}


def _load(csv, synthetic):
    if synthetic or not os.path.exists(csv):
        if not synthetic:
            print(f"[data] {csv} not found, using synthetic series")
        t = np.arange(3000)[:, None]
        rng = np.random.RandomState(0)
        x = np.sin(2 * math.pi * t / (20 + 7 * np.arange(6))) + 0.1 * rng.randn(3000, 6)
        return x.astype(np.float32), [f"sensor_{i}" for i in range(6)]
    import pandas as pd
    df = pd.read_csv(csv)
    cols = [c for c in df.columns if c.lower() not in ("timestamp", "time", "t", "date", "datetime", "index")]
    return df[cols].interpolate().bfill().values.astype(np.float32), cols


def build_datasets(cfg):
    kw = cfg.data_kwargs()
    ctx, hor = kw.get("context", 96), kw.get("horizon", 24)
    stride, frac = kw.get("stride", 1), kw.get("train_frac", 0.85)
    csv = kw.get("csv", "sensors.csv")
    if not os.path.isabs(csv) and not os.path.exists(csv):
        csv = os.path.join(cfg.data_dir, csv)
    x, cols = _load(csv, kw.get("synthetic", False))
    n_tr = int(len(x) * frac)
    mean, std = x[:n_tr].mean(0), x[:n_tr].std(0) + 1e-6
    z = torch.from_numpy((x - mean) / std)
    tr_starts = np.arange(0, n_tr - ctx - hor + 1, stride)
    va_starts = np.arange(n_tr - ctx, len(x) - ctx - hor + 1, max(stride, hor // 2))  # targets all in val period
    tr = WindowDS(z, tr_starts, ctx, hor, cols)
    va = WindowDS(z, va_starts, ctx, hor, cols)
    tr.mean, tr.std, tr.n_rows = mean, std, len(x)
    return tr, va


def log_samples(batch, outputs, n=8):
    """Table of figures: context + true future (+ forecast when outputs exist), one sensor per row."""
    import wandb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ctx, tgt = batch["context"], batch["target"]
    pred = outputs["preds"] if outputs is not None else None
    T, H = ctx.shape[1], tgt.shape[1]
    table = wandb.Table(columns=["idx", "sensor", "plot", "mae", "naive_mae"])
    for i in range(min(n, len(ctx))):
        sensor = i % ctx.shape[2]
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.plot(range(T), ctx[i, :, sensor], label="context")
        ax.plot(range(T, T + H), tgt[i, :, sensor], label="truth")
        mae = naive = float("nan")
        if pred is not None:
            ax.plot(range(T, T + H), pred[i, :, sensor], "--", label="forecast")
            mae = float((pred[i, :, sensor] - tgt[i, :, sensor]).abs().mean())
        naive = float((ctx[i, -1:, sensor] - tgt[i, :, sensor]).abs().mean())
        ax.set_title(f"window {i}, sensor_{sensor} (standardised)", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        table.add_data(i, f"sensor_{sensor}", wandb.Image(fig), mae, naive)
        plt.close(fig)
    return {"forecasts": table}


def dataset_summary(train_ds, val_ds):
    return {"n_rows": int(train_ds.n_rows), "train_windows": len(train_ds), "val_windows": len(val_ds),
            "context": train_ds.c, "horizon": train_ds.h, "sensors": train_ds.cols,
            "train_mean": [round(float(v), 4) for v in train_ds.mean],
            "train_std": [round(float(v), 4) for v in train_ds.std]}
