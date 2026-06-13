"""Native Vision Transformer (ViT) image classifier.

MODEL CONTRACT
    `build_model(cfg) -> nn.Module`. `forward(image, label)` returns
    `{"loss", "metrics": {"acc"}, "logits"}`; the loss is computed inside
    `forward` so DDP/FSDP2 synchronise gradients correctly. `fsdp_units()`
    returns the transformer blocks so FSDP2 shards block by block.

The architecture is written with `torch` primitives only. Its structure
follows the standard ViT (patch embedding, class token, learned positional
embedding, pre-norm blocks); torchvision's `vision_transformer.py` was
read for reference and is not imported. Every attention layer is an
`attention.Attention` built with `use_flash=cfg.use_flash_attention`.

Scaling up later: raise `dim`, `depth`, `num_heads` and `img_size` through
`--model_args`; nothing else changes.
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

    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: float, use_flash: bool
    ) -> None:
        """Initializes the block.

        Args:
            dim: Embedding size.
            num_heads: Attention heads; must divide `dim`.
            mlp_ratio: Hidden size of the MLP as a multiple of `dim`.
            use_flash: Whether attention uses the flash backend.
        """
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = attention.Attention(
            dim, num_heads, causal=False, use_flash=use_flash)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the block with residual connections.

        Args:
            x: Tensor of shape (batch, tokens, dim).

        Returns:
            Tensor of the same shape.
        """
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """Vision Transformer classifier.

    Attributes:
        patch_embed: Strided convolution turning patches into tokens.
        cls_token: Learned class token prepended to the sequence.
        pos: Learned positional embedding.
        blocks: The transformer blocks.
        norm: Final layer norm.
        head: Classification layer on the class token.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        num_classes: int = 3,
        label_smoothing: float = 0.0,
        use_flash: bool = True,
    ) -> None:
        """Initializes the model.

        Args:
            img_size: Side length of the (square) input image.
            patch_size: Side length of a patch; must divide `img_size`.
            in_chans: Number of input channels.
            dim: Embedding size.
            depth: Number of transformer blocks.
            num_heads: Attention heads per block.
            mlp_ratio: MLP hidden size as a multiple of `dim`.
            num_classes: Number of output classes.
            label_smoothing: Label smoothing of the training loss.
            use_flash: Whether attention uses the flash backend.

        Raises:
            ValueError: If `patch_size` does not divide `img_size`.
        """
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError("patch_size must divide img_size.")
        self.label_smoothing = label_smoothing
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            in_chans, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        self.blocks = nn.ModuleList(
            Block(dim, num_heads, mlp_ratio, use_flash)
            for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initializes linear layers with a truncated normal.

        Args:
            module: Sub-module visited by `Module.apply`.
        """
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)

    def fsdp_units(self) -> list[nn.Module]:
        """Returns the blocks FSDP2 should shard individually.

        Returns:
            The list of transformer blocks.
        """
        return list(self.blocks)

    def forward(
        self, image: torch.Tensor, label: torch.Tensor
    ) -> dict[str, Any]:
        """Computes logits, loss and accuracy.

        Args:
            image: Float images of shape (batch, channels, height, width).
            label: Integer class labels of shape (batch,).

        Returns:
            Dict with `loss`, `metrics` (`acc`) and `logits`.
        """
        tokens = self.patch_embed(image).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        h = torch.cat([cls, tokens], dim=1) + self.pos
        for block in self.blocks:
            h = block(h)
        logits = self.head(self.norm(h)[:, 0])
        loss = F.cross_entropy(
            logits.float(), label, label_smoothing=self.label_smoothing)
        accuracy = (logits.argmax(-1) == label).float().mean()
        return {"loss": loss, "metrics": {"acc": accuracy}, "logits": logits}


def build_model(cfg: Any) -> nn.Module:
    """Builds the model from the configuration.

    Args:
        cfg: The project `Config`; uses `model_args` and
            `use_flash_attention`.

    Returns:
        The (unwrapped) model.
    """
    return ViT(use_flash=cfg.use_flash_attention, **cfg.model_kwargs())
