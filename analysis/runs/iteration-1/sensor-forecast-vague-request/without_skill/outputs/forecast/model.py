import math
import torch
import torch.nn as nn


class Forecaster(nn.Module):
    """Transformer encoder over time (each step = all sensors embedded), direct multi-horizon head,
    plus a last-value residual so the model starts at the persistence baseline."""

    def __init__(self, n_sensors, context, horizon, d_model=64, nhead=4, layers=2, ff=128, dropout=0.1):
        super().__init__()
        self.H, self.n = horizon, n_sensors
        self.inp = nn.Linear(n_sensors, d_model)
        self.pos = nn.Parameter(torch.randn(1, context, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon * n_sensors)

    def forward(self, x):  # x: B,L,S
        h = self.enc(self.inp(x) + self.pos)
        h = self.norm(h[:, -1])
        out = self.head(h).view(-1, self.H, self.n)
        return out + x[:, -1:, :]


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
