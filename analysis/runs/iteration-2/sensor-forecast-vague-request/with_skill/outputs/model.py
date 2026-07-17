"""Patch-transformer forecaster for six sensor channels.

MODEL CONTRACT
    `build_model(cfg) -> nn.Module`; `forward(x, y, start)` returns a dict with
    `loss`, `metrics` and `pred` (the forecast), the loss computed inside
    `forward` so DDP/FSDP gradient sync stays correct.

Architecture (why): the series are smooth and periodic with strong
autocorrelation, so the model is a small PatchTST-style encoder (structure
follows the PatchTST paper; no external code is imported). Consecutive
timesteps are grouped into patches (one token = `patch_len` steps of all
sensors), which shortens the attention sequence and lets cross-sensor
interaction happen inside the token. The forecast is predicted as a residual
on top of the last observed value, so an untrained model equals the naive
baseline and training can only improve on it.

NATIVE CODE ONLY
    Everything is built from `torch` primitives; all attention goes through
    `attention.Attention` with `use_flash=cfg.use_flash_attention`.
"""

from typing import Any

import torch
from torch import nn

import attention

class Block(nn.Module):
    """Pre-norm transformer block: attention followed by an MLP.

    Attributes:
        norm1: Layer norm before attention.
        attn: Self-attention layer.
        norm2: Layer norm before the MLP.
        mlp: Two-layer feed-forward network with GELU.
    """

    def __init__(self, dim: int, num_heads: int, use_flash: bool) -> None:
        """Initializes the block.

        Args:
            dim: Embedding size.
            num_heads: Attention heads; must divide `dim`.
            use_flash: Whether attention uses the flash backend.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = attention.Attention(
            dim, num_heads, causal=False, use_flash=use_flash)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the block with residual connections.

        Args:
            x: Tensor of shape (batch, tokens, dim).

        Returns:
            Tensor of the same shape.
        """
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchForecaster(nn.Module):
    """Encoder over patches of the context window, linear forecast head.

    Attributes:
        patch_len: Timesteps per patch.
        horizon: Number of future steps predicted.
        num_sensors: Number of input/output channels.
        embed: Linear embedding of a flattened patch.
        pos: Learned positional embedding.
        blocks: The transformer blocks.
        norm: Final layer norm.
        head: Maps all tokens to the full forecast.
    """

    def __init__(
        self,
        context: int = 96,
        horizon: int = 24,
        num_sensors: int = 6,
        patch_len: int = 8,
        dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        use_flash: bool = True,
    ) -> None:
        """Initializes the forecaster.

        Args:
            context: Past timesteps given to the model; divisible by
                `patch_len`.
            horizon: Future timesteps to predict.
            num_sensors: Number of sensor channels.
            patch_len: Timesteps per patch.
            dim: Embedding size.
            depth: Number of transformer blocks.
            num_heads: Attention heads per block.
            use_flash: Whether attention uses the flash backend.

        Raises:
            ValueError: If `context` is not divisible by `patch_len`.
        """
        super().__init__()
        if context % patch_len != 0:
            raise ValueError("context must be divisible by patch_len.")
        self.patch_len = patch_len
        self.horizon = horizon
        self.num_sensors = num_sensors
        num_patches = context // patch_len
        self.embed = nn.Linear(patch_len * num_sensors, dim)
        self.pos = nn.Parameter(torch.zeros(1, num_patches, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            Block(dim, num_heads, use_flash) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(num_patches * dim, horizon * num_sensors)
        # Zero init: the untrained model forecasts "last value persists".
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def fsdp_units(self) -> list[nn.Module]:
        """Returns the blocks FSDP2 should shard individually.

        Returns:
            The list of transformer blocks.
        """
        return list(self.blocks)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, start: torch.Tensor
    ) -> dict[str, Any]:
        """Forecasts the next `horizon` steps and scores them.

        Args:
            x: Standardised context, shape (batch, context, sensors).
            y: Standardised true future, shape (batch, horizon, sensors).
            start: Index of each window's first target step; unused by the
                model, accepted because the dataset returns it for logging.

        Returns:
            Dict with `loss` (MSE), `metrics` (`mae`, `rmse`, `naive_mae`,
            `skill` = 1 - mse/naive_mse, and `mae_s<k>` per sensor) and `pred`.
        """
        del start
        batch, context, sensors = x.shape
        last = x[:, -1:, :]
        # Remove the level so the encoder sees only the shape of the signal.
        patches = (x - last).reshape(batch, -1, self.patch_len * sensors)
        h = self.embed(patches) + self.pos
        for block in self.blocks:
            h = block(h)
        delta = self.head(self.norm(h).flatten(1))
        pred = last + delta.view(batch, self.horizon, sensors)
        error = pred.float() - y.float()
        loss = error.pow(2).mean()
        with torch.no_grad():
            naive_error = last.float() - y.float()
            naive_mse = naive_error.pow(2).mean()
            metrics = {
                "mae": error.abs().mean(),
                "rmse": loss.sqrt(),
                "naive_mae": naive_error.abs().mean(),
                "skill": 1.0 - loss / naive_mse.clamp_min(1e-8),
            }
            per_sensor = error.abs().mean(dim=(0, 1))
            for k in range(sensors):
                metrics[f"mae_s{k}"] = per_sensor[k]
        return {"loss": loss, "metrics": metrics, "pred": pred}


def build_model(cfg: Any) -> nn.Module:
    """Builds the model from the configuration.

    Args:
        cfg: The project `Config`; uses `model_args`, `data_args` (for
            `context`/`horizon`) and `use_flash_attention`.

    Returns:
        The (unwrapped) model.
    """
    data_args = cfg.data_kwargs()
    kwargs = {"context": data_args.get("context", 96),
              "horizon": data_args.get("horizon", 24)}
    kwargs.update(cfg.model_kwargs())
    return PatchForecaster(use_flash=cfg.use_flash_attention, **kwargs)
