"""Multivariate forecaster: GRU encoder -> linear head predicting `horizon` future steps of all sensors.

Contract: build_model(cfg) -> nn.Module; forward(context, target) -> {"loss","metrics","preds"}.
Inputs are already standardised per sensor (see data.py). Prediction = last observed value + learned
delta (residual-to-naive), so the model starts at the naive baseline and only has to learn the improvement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUForecaster(nn.Module):
    def __init__(self, n_sensors=6, hidden=128, layers=2, horizon=24, dropout=0.1):
        super().__init__()
        self.n_sensors, self.horizon = n_sensors, horizon
        self.inp = nn.Linear(n_sensors, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, horizon * n_sensors)

    def forward(self, context, target):
        # context: (B, T, S)  target: (B, H, S)
        h, _ = self.gru(self.inp(context))
        delta = self.head(self.norm(h[:, -1])).view(-1, self.horizon, self.n_sensors)
        preds = context[:, -1:, :] + delta
        loss = F.smooth_l1_loss(preds.float(), target.float(), beta=0.5)  # robust MSE/MAE blend
        with torch.no_grad():
            p, t = preds.float(), target.float()
            naive = context[:, -1:, :].float().expand_as(t)
            metrics = {"mae": (p - t).abs().mean(), "mse": ((p - t) ** 2).mean(),
                       "naive_mae": (naive - t).abs().mean(), "naive_mse": ((naive - t) ** 2).mean()}
        return {"loss": loss, "metrics": metrics, "preds": preds}


def build_model(cfg) -> nn.Module:
    kw = cfg.model_kwargs()
    kw.setdefault("horizon", cfg.data_kwargs().get("horizon", 24))
    return GRUForecaster(**kw)
