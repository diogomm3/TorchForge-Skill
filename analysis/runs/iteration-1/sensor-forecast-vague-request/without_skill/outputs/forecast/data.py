"""Windowed multivariate time-series dataset with chronological split."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_csv(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.lower() not in ("timestamp", "time", "date")]
    if df[cols].isna().any().any():  # fill gaps; sensors are contiguous
        df[cols] = df[cols].interpolate(limit_direction="both")
    return df[cols].to_numpy(np.float32), cols


def split_and_normalize(x, train_frac, val_frac):
    n = len(x)
    n_tr, n_va = int(n * train_frac), int(n * val_frac)
    mean, std = x[:n_tr].mean(0), x[:n_tr].std(0) + 1e-8  # train stats only: no leakage
    z = (x - mean) / std
    return z, (0, n_tr), (n_tr, n_tr + n_va), (n_tr + n_va, n), mean, std


class WindowDataset(Dataset):
    """Item i: input z[s+i : s+i+L], target next H steps. Windows never cross split boundaries;
    val/test inputs may use earlier context (the context length L before the split start)."""

    def __init__(self, z, start, end, context, horizon, ctx_from_prev=False):
        self.z = torch.from_numpy(z)
        self.L, self.H = context, horizon
        lo = max(0, start - context) if ctx_from_prev else start
        self.lo = lo
        self.n = max(0, end - lo - context - horizon + 1)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        a = self.lo + i
        return self.z[a:a + self.L], self.z[a + self.L:a + self.L + self.H]
