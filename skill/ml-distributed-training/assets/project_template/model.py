"""Model definition. Replace the body, keep the contract.

MODEL CONTRACT
    `build_model(cfg) -> nn.Module`

    The module's `forward` receives the batch dict unpacked as keyword
    arguments (`model(**batch)`) and MUST return a dict:

    * `"loss"`: scalar tensor, computed INSIDE `forward`.
    * `"metrics"` (optional): dict of scalar tensors (per-batch means) that
      are averaged over the evaluation set.
    * any other tensors (`"logits"`, `"preds"`, ...) that `data.log_samples`
      wants to display.

    Why the loss lives in `forward`: DDP and FSDP only synchronise gradients
    correctly for computation done inside the wrapped module's forward, and it
    keeps `train.py` model-agnostic.

    Optional: `fsdp_units(self) -> list[nn.Module]` returning the repeated
    blocks, so FSDP2 shards (and all-gathers) block by block.

NATIVE CODE ONLY
    Build every layer from `torch` primitives and the project's own modules.
    Do not import model code from torchvision, timm, monai, transformers or
    similar libraries. Reading their source for reference is encouraged;
    re-implement what you need here. All attention goes through
    `attention.Attention` and receives `use_flash=cfg.use_flash_attention`.

This stub is a tiny transformer classifier on synthetic data, so the template
runs end to end before any real model exists. Delete it when writing the real
one.
"""

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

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


class TinyTransformerClassifier(nn.Module):
    """Treats a flat feature vector as a short token sequence and classifies.

    Attributes:
        num_tokens: Number of tokens the input vector is split into.
        embed: Linear embedding of each token.
        drop: Dropout applied to the embedded tokens.
        pos: Learned positional embedding.
        blocks: The transformer blocks.
        norm: Final layer norm.
        head: Classification layer.
    """

    def __init__(
        self,
        in_dim: int = 32,
        num_tokens: int = 8,
        dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        num_classes: int = 4,
        use_flash: bool = True,
        dropout: float = 0.1,
    ) -> None:
        """Initializes the classifier.

        Args:
            in_dim: Length of the input feature vector; divisible by
                `num_tokens`.
            num_tokens: Tokens the vector is split into.
            dim: Embedding size.
            depth: Number of transformer blocks.
            num_heads: Attention heads per block.
            num_classes: Number of output classes.
            use_flash: Whether attention uses the flash backend.
            dropout: Dropout on the embedded tokens (0 disables). It makes
                `resume_test.py` a real test of RNG restoration.

        Raises:
            ValueError: If `in_dim` is not divisible by `num_tokens`.
        """
        super().__init__()
        if in_dim % num_tokens != 0:
            raise ValueError("in_dim must be divisible by num_tokens.")
        self.num_tokens = num_tokens
        self.embed = nn.Linear(in_dim // num_tokens, dim)
        self.drop = nn.Dropout(dropout)
        self.pos = nn.Parameter(torch.zeros(1, num_tokens, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            Block(dim, num_heads, use_flash) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def fsdp_units(self) -> list[nn.Module]:
        """Returns the blocks FSDP2 should shard individually.

        Returns:
            The list of transformer blocks.
        """
        return list(self.blocks)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
        """Computes logits, loss and accuracy.

        Args:
            x: Float features of shape (batch, in_dim).
            y: Integer class labels of shape (batch,).

        Returns:
            Dict with `loss`, `metrics` (`acc`) and `logits`.
        """
        tokens = x.view(x.shape[0], self.num_tokens, -1)
        h = self.drop(self.embed(tokens) + self.pos)
        for block in self.blocks:
            h = block(h)
        logits = self.head(self.norm(h).mean(dim=1))
        loss = F.cross_entropy(logits, y)
        accuracy = (logits.argmax(-1) == y).float().mean()
        return {"loss": loss, "metrics": {"acc": accuracy}, "logits": logits}


def build_model(cfg: Any) -> nn.Module:
    """Builds the model from the configuration.

    Args:
        cfg: The project `Config`; uses `model_args` and
            `use_flash_attention`.

    Returns:
        The (unwrapped) model.
    """
    return TinyTransformerClassifier(
        use_flash=cfg.use_flash_attention, **cfg.model_kwargs())
