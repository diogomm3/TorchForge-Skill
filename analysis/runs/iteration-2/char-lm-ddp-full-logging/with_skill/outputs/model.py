"""GPT-style character-level language model (decoder-only, native torch).

MODEL CONTRACT
    `build_model(cfg) -> nn.Module`; `forward(input_ids, labels)` returns
    `{"loss", "metrics", "logits"}` with the loss computed inside `forward`
    (so DDP/FSDP gradient sync stays correct and `train.py` model-agnostic).
    `fsdp_units()` returns the transformer blocks.

NATIVE CODE ONLY
    Built from `torch` primitives and `attention.Attention` (causal, with
    `use_flash=cfg.use_flash_attention`). Structure follows the usual GPT-2
    block layout (read for reference; nothing is imported). The output head is
    tied to the token embedding.

Model args (`--model_args` JSON): `vocab` (padded size, default 64), `d_model`,
`n_layer`, `n_head`, `ctx`, `dropout`.
"""

import math
from typing import Any, Optional

import torch
from torch import nn
import torch.nn.functional as F

import attention


class Block(nn.Module):
    """Pre-norm causal transformer block.

    Attributes:
        norm1: Layer norm before attention.
        attn: Causal self-attention.
        norm2: Layer norm before the MLP.
        mlp: Feed-forward network with GELU.
    """

    def __init__(
        self, dim: int, num_heads: int, dropout: float, use_flash: bool
    ) -> None:
        """Initializes the block.

        Args:
            dim: Embedding size.
            num_heads: Attention heads; must divide `dim`.
            dropout: Dropout on the residual branches. Attention-weight dropout
                is off because the CPU flash kernel rejects it.
            use_flash: Whether attention uses the flash backend.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = attention.Attention(
            dim, num_heads, causal=True, dropout=0.0, use_flash=use_flash)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the block with residual connections.

        Args:
            x: Tensor of shape (batch, time, dim).

        Returns:
            Tensor of the same shape.
        """
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.mlp(self.norm2(x)))


class CharGPT(nn.Module):
    """Decoder-only transformer over characters.

    Attributes:
        ctx: Maximum context length.
        tok: Token embedding (also used as the tied output head).
        pos: Learned positional embedding.
        drop: Embedding dropout.
        blocks: The transformer blocks.
        norm: Final layer norm.
    """

    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 256,
        n_layer: int = 6,
        n_head: int = 8,
        ctx: int = 256,
        dropout: float = 0.1,
        use_flash: bool = True,
    ) -> None:
        """Initializes the model.

        Args:
            vocab: Vocabulary size (padded; unused ids are never targets).
            d_model: Embedding size.
            n_layer: Number of blocks.
            n_head: Attention heads per block.
            ctx: Maximum sequence length.
            dropout: Dropout probability.
            use_flash: Whether attention uses the flash backend.
        """
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            Block(d_model, n_head, dropout, use_flash)
            for _ in range(n_layer))
        self.norm = nn.LayerNorm(d_model)
        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*n_layer) (GPT-2 style) so the
        # residual stream variance does not grow with depth.
        scale = 0.02 / math.sqrt(2 * n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=scale)
            nn.init.normal_(block.mlp[2].weight, std=scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initializes linear and embedding weights with std 0.02.

        Args:
            module: Sub-module visited by `Module.apply`.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def fsdp_units(self) -> list[nn.Module]:
        """Returns the blocks FSDP2 should shard individually.

        Returns:
            The list of transformer blocks.
        """
        return list(self.blocks)

    def forward(
        self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> dict[str, Any]:
        """Computes logits and, if labels are given, loss and metrics.

        Args:
            input_ids: Long tensor (batch, time) with time <= ctx.
            labels: Long tensor (batch, time) of next-character targets, or
                None (generation).

        Returns:
            Dict with `logits` and, with labels, `loss` and `metrics`
            (`acc`, token accuracy).
        """
        time = input_ids.shape[1]
        pos = torch.arange(time, device=input_ids.device)
        h = self.drop(self.tok(input_ids) + self.pos(pos))
        for block in self.blocks:
            h = block(h)
        logits = F.linear(self.norm(h), self.tok.weight)
        out: dict[str, Any] = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(
                logits.flatten(0, 1).float(), labels.flatten())
            out["metrics"] = {"acc": (logits.argmax(-1) == labels)
                              .float().mean()}
        return out


def build_model(cfg: Any) -> nn.Module:
    """Builds the model from the configuration.

    Args:
        cfg: The project `Config`; uses `model_args` and
            `use_flash_attention`.

    Returns:
        The (unwrapped) model.
    """
    return CharGPT(use_flash=cfg.use_flash_attention, **cfg.model_kwargs())
