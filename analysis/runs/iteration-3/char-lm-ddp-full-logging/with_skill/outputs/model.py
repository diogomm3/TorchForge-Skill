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

Here: a GPT-style character-level language model (pre-norm decoder-only
transformer, learned positions, tied input/output embeddings).
"""

import math
from typing import Any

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
        mlp: Two-layer feed-forward network with GELU.
    """

    def __init__(
        self, dim: int, num_heads: int, dropout: float, use_flash: bool
    ) -> None:
        """Initializes the block.

        Args:
            dim: Embedding size.
            num_heads: Attention heads; must divide `dim`.
            dropout: Dropout on the residual branches.
            use_flash: Whether attention uses the flash backend.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # No attention-weight dropout: the flash kernels do not support it on
        # every backend; residual and embedding dropout regularize instead.
        self.attn = attention.Attention(
            dim, num_heads, causal=True, use_flash=use_flash)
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
    """Decoder-only transformer over a character vocabulary.

    Attributes:
        ctx: Maximum context length.
        tok: Token embedding, tied with the output head.
        pos: Learned positional embedding.
        drop: Embedding dropout.
        blocks: The transformer blocks.
        norm: Final layer norm.
    """

    def __init__(
        self,
        vocab: int = 128,
        d_model: int = 384,
        n_layer: int = 6,
        n_head: int = 6,
        ctx: int = 256,
        dropout: float = 0.1,
        use_flash: bool = True,
    ) -> None:
        """Initializes the model.

        Args:
            vocab: Number of distinct characters.
            d_model: Embedding size.
            n_layer: Number of blocks.
            n_head: Attention heads per block.
            ctx: Maximum context length.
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
        # Scale residual-branch output projections (GPT-2 style) so the
        # residual stream variance does not grow with depth.
        scale = 0.02 / math.sqrt(2 * n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=scale)
            nn.init.normal_(block.mlp[2].weight, std=scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initializes linear and embedding weights with std 0.02.

        Args:
            module: Submodule visited by `Module.apply`.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def fsdp_units(self) -> list[nn.Module]:
        """Returns the blocks FSDP2 should shard individually.

        Returns:
            The list of transformer blocks.
        """
        return list(self.blocks)

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor
    ) -> dict[str, Any]:
        """Computes next-character logits, loss and accuracy.

        Args:
            input_ids: Long tensor (batch, time) with time <= ctx.
            labels: Long tensor (batch, time), `input_ids` shifted by one.

        Returns:
            Dict with `loss`, `metrics` (`acc`) and `logits`.
        """
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        h = self.drop(self.tok(input_ids) + self.pos(positions))
        for block in self.blocks:
            h = block(h)
        # Tied head: reuse the embedding matrix as output projection.
        logits = F.linear(self.norm(h), self.tok.weight)
        loss = F.cross_entropy(
            logits.float().view(-1, logits.shape[-1]), labels.reshape(-1))
        accuracy = (logits.argmax(-1) == labels).float().mean()
        return {"loss": loss, "metrics": {"acc": accuracy}, "logits": logits}


def build_model(cfg: Any) -> nn.Module:
    """Builds the model from the configuration.

    Args:
        cfg: The project `Config`; uses `model_args`, `data_args` and
            `use_flash_attention`. `vocab` and `ctx` default to the values
            implied by the data.

    Returns:
        The (unwrapped) model.
    """
    import data  # pylint: disable=import-outside-toplevel

    kwargs = cfg.model_kwargs()
    kwargs.setdefault("vocab", len(data.read_vocab(cfg)))
    kwargs.setdefault("ctx", int(cfg.data_kwargs().get("ctx", 256)))
    return CharGPT(use_flash=cfg.use_flash_attention, **kwargs)
