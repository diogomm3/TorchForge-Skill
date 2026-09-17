"""Tabular MLP classifier for data.csv (8 numeric features, 3 classes).

Contract: `build_model(cfg)` returns a module whose `forward(x, y)` returns a
dict with `loss`, `metrics` (`acc`) and `logits`. The loss is computed inside
`forward` so DDP synchronises gradients correctly.

The model is a small residual MLP written with `torch` primitives only. It has
no attention layers, so `--use_flash_attention` has no effect here; it is kept
so the project flag set is identical across models.
"""

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Pre-norm residual feed-forward block.

    Attributes:
        norm: Layer norm over the feature dimension.
        net: Linear-GELU-dropout-linear stack.
    """

    def __init__(self, dim: int, dropout: float) -> None:
        """Initializes the block.

        Args:
            dim: Hidden size.
            dropout: Dropout probability inside the block.
        """
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the block with a residual connection.

        Args:
            x: Tensor of shape (batch, dim).

        Returns:
            Tensor of the same shape.
        """
        return x + self.net(self.norm(x))


class TabularMLP(nn.Module):
    """Residual MLP classifier for tabular features.

    Attributes:
        inp: Input projection.
        blocks: Residual blocks.
        norm: Final layer norm.
        head: Classification layer.
    """

    def __init__(
        self, in_dim: int = 8, dim: int = 64, depth: int = 2,
        num_classes: int = 3, dropout: float = 0.1,
    ) -> None:
        """Initializes the classifier.

        Args:
            in_dim: Number of input features.
            dim: Hidden size.
            depth: Number of residual blocks.
            num_classes: Number of classes.
            dropout: Dropout inside blocks (also exercises RNG resume).
        """
        super().__init__()
        self.inp = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList(
            ResidualBlock(dim, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def fsdp_units(self) -> list[nn.Module]:
        """Returns the blocks FSDP2 should shard individually.

        Returns:
            The list of residual blocks.
        """
        return list(self.blocks)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
        """Computes logits, loss and accuracy.

        Args:
            x: Float features of shape (batch, in_dim).
            y: Integer labels of shape (batch,).

        Returns:
            Dict with `loss`, `metrics` (`acc`) and `logits`.
        """
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        logits = self.head(self.norm(h))
        loss = F.cross_entropy(logits, y)
        accuracy = (logits.argmax(-1) == y).float().mean()
        return {"loss": loss, "metrics": {"acc": accuracy}, "logits": logits}


def build_model(cfg: Any) -> nn.Module:
    """Builds the model from the configuration.

    Args:
        cfg: The project `Config`; uses `model_args`.

    Returns:
        The (unwrapped) model.
    """
    return TabularMLP(**cfg.model_kwargs())
