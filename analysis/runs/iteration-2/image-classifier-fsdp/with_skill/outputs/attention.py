"""Native multi-head self-attention with a switchable flash-attention path.

Every attention layer in a project MUST be an instance of `Attention` from this
module. Models must not call `scaled_dot_product_attention` or
`nn.MultiheadAttention` directly (enforced by `check_conventions.py`). Keeping a
single implementation guarantees that two runs with the same configuration
execute exactly the same attention code.

The module has two mutually exclusive code paths, selected by the
`use_flash` constructor argument (wired to `Config.use_flash_attention`):

* `use_flash=True`: `torch.nn.functional.scaled_dot_product_attention` with the
  backend restricted to `SDPBackend.FLASH_ATTENTION`. If the flash kernel
  cannot serve the call (for example an arbitrary mask on CUDA, fp32 on CUDA,
  or an unsupported head dimension) PyTorch raises an error. There is
  deliberately no silent fallback to another backend, so a run never changes
  implementation behind your back.
* `use_flash=False`: an explicit reference implementation,
  `softmax(Q K^T / sqrt(d)) V`, written out in plain tensor operations. It
  supports arbitrary boolean masks, and is the path to use for debugging and
  for the equivalence test in `smoke_test.py`.

Both paths are implemented natively with `torch`; the external `flash-attn`
package is intentionally not used.

Example:
    >>> attn = Attention(dim=64, num_heads=4, causal=True, use_flash=False)
    >>> y = attn(torch.randn(2, 10, 64))
    >>> y.shape
    torch.Size([2, 10, 64])
"""

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import attention as torch_attention
import torch.nn.functional as F


class Attention(nn.Module):
    """Multi-head self-attention over a (batch, time, channels) tensor.

    Attributes:
        dim: Embedding size of the input and output.
        num_heads: Number of attention heads. `dim` must be divisible by it.
        head_dim: Size of each head, `dim // num_heads`.
        causal: Whether position t may only attend to positions <= t.
        dropout: Dropout probability applied to the attention weights while
            training.
        use_flash: Whether the flash-attention path is used (see module
            docstring).
        cross: Whether this layer attends to a separate `context` sequence
            (cross-attention) instead of to its own input.
        qkv: Fused linear layer producing queries, keys and values
            (self-attention only).
        q_proj: Query projection (cross-attention only).
        kv_proj: Fused key/value projection of the context (cross-attention
            only).
        proj: Output projection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        causal: bool = False,
        dropout: float = 0.0,
        bias: bool = True,
        use_flash: bool = True,
        cross: bool = False,
    ) -> None:
        """Initializes the attention layer.

        Args:
            dim: Embedding size of the input and output.
            num_heads: Number of attention heads. Must divide `dim`.
            causal: If True, applies a causal (lower-triangular) mask.
            dropout: Dropout probability on the attention weights.
            bias: Whether the linear projections have a bias term.
            use_flash: If True use the flash backend, otherwise the explicit
                reference implementation.
            cross: If True build a cross-attention layer whose keys and
                values come from a `context` tensor passed to `forward`.

        Raises:
            ValueError: If `dim` is not divisible by `num_heads`.
        """
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal
        self.dropout = dropout
        self.use_flash = use_flash
        self.cross = cross
        if cross:
            self.q_proj = nn.Linear(dim, dim, bias=bias)
            self.kv_proj = nn.Linear(dim, 2 * dim, bias=bias)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies self- or cross-attention.

        Args:
            x: Input of shape (batch, time, dim); the queries come from it.
            attn_mask: Optional boolean mask broadcastable to
                (batch, heads, time, context_time) where True means "may
                attend". Only supported when `use_flash` is False.
            context: Sequence of shape (batch, context_time, dim) providing
                keys and values. Required if and only if `cross` is True.

        Returns:
            Tensor of shape (batch, time, dim).

        Raises:
            ValueError: If `attn_mask` is given while `use_flash` is True, or
                if `context` does not match the layer's `cross` setting.
        """
        batch, time, _ = x.shape
        if self.cross != (context is not None):
            raise ValueError(
                "`context` must be given exactly when the layer was built "
                "with cross=True.")
        if self.cross:
            q = self.q_proj(x).view(batch, time, self.num_heads, self.head_dim)
            q = q.transpose(1, 2)
            kv = self.kv_proj(context).view(
                batch, context.shape[1], 2, self.num_heads, self.head_dim)
            k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        else:
            qkv = self.qkv(x).view(batch, time, 3, self.num_heads,
                                   self.head_dim)
            # (3, batch, heads, time, head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.use_flash:
            out = self._flash(q, k, v, attn_mask)
        else:
            out = self._reference(q, k, v, attn_mask)
        out = out.transpose(1, 2).reshape(batch, time, self.dim)
        return self.proj(out)

    def _flash(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Runs the flash-attention backend of PyTorch SDPA.

        Args:
            q: Queries of shape (batch, heads, time, head_dim).
            k: Keys, same shape as `q`.
            v: Values, same shape as `q`.
            attn_mask: Must be None; the flash kernels only support the
                causal / unmasked cases.

        Returns:
            Attention output with the same shape as `q`.

        Raises:
            ValueError: If `attn_mask` is not None.
        """
        if attn_mask is not None:
            raise ValueError(
                "use_flash_attention=True supports only causal or unmasked "
                "attention. Remove the mask (e.g. pack sequences instead of "
                "padding) or set use_flash_attention=False."
            )
        dropout_p = self.dropout if self.training else 0.0
        # Restrict to the flash backend so that an unsupported configuration
        # fails loudly instead of silently using another kernel.
        backend = torch_attention.SDPBackend.FLASH_ATTENTION
        with torch_attention.sdpa_kernel(backend):
            return F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=self.causal
            )

    def _reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Computes softmax(Q K^T / sqrt(d)) V with plain tensor operations.

        Args:
            q: Queries of shape (batch, heads, time, head_dim).
            k: Keys, same shape as `q`.
            v: Values, same shape as `q`.
            attn_mask: Optional boolean mask, True where attention is allowed.

        Returns:
            Attention output with the same shape as `q`.
        """
        q_len, k_len = q.shape[-2], k.shape[-2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            allowed = torch.tril(torch.ones(
                q_len, k_len, dtype=torch.bool, device=q.device))
            scores = scores.masked_fill(~allowed, float("-inf"))
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        # Softmax in float32 for numerical stability under bf16/fp16.
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        if self.training and self.dropout > 0.0:
            weights = F.dropout(weights, p=self.dropout)
        return torch.matmul(weights, v)


@torch.no_grad()
def max_flash_vs_reference_diff(attn: Attention, x: torch.Tensor) -> float:
    """Measures how far the flash path is from the reference path.

    Both paths are evaluated on the same input with dropout disabled and the
    layer's original `use_flash` setting is restored afterwards.

    Args:
        attn: The attention layer to test.
        x: Input of shape (batch, time, dim).

    Returns:
        The maximum absolute difference between the two outputs.
    """
    was_training, original = attn.training, attn.use_flash
    attn.eval()
    try:
        attn.use_flash = True
        flash = attn(x)
        attn.use_flash = False
        reference = attn(x)
    finally:
        attn.use_flash = original
        attn.train(was_training)
    return (flash - reference).abs().max().item()


def _self_test() -> None:
    """Checks flash/reference equivalence for causal and non-causal layers.

    Raises:
        AssertionError: If the two paths disagree by more than 1e-5.
    """
    torch.manual_seed(0)
    for causal in (False, True):
        layer = Attention(dim=64, num_heads=4, causal=causal, use_flash=True)
        diff = max_flash_vs_reference_diff(layer, torch.randn(2, 16, 64))
        assert diff < 1e-5, f"causal={causal}: max diff {diff:.2e}"
        print(f"causal={causal}: flash vs reference max diff {diff:.2e} OK")
    cross = Attention(dim=64, num_heads=4, use_flash=True, cross=True)
    cross.eval()
    x, context = torch.randn(2, 16, 64), torch.randn(2, 10, 64)
    with torch.no_grad():
        flash = cross(x, context=context)
        cross.use_flash = False
        reference = cross(x, context=context)
    diff = (flash - reference).abs().max().item()
    assert diff < 1e-5, f"cross-attention max diff {diff:.2e}"
    print(f"cross-attention: flash vs reference max diff {diff:.2e} OK")


if __name__ == "__main__":
    _self_test()
