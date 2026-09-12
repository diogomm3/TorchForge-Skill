"""Small GPT-style character-level language model (decoder-only, pre-LN, tied embeddings).

Contract (see template): forward(input_ids, labels) -> {"loss", "metrics", "logits"}.
Loss is computed inside forward so DDP/FSDP gradient sync is correct.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.fc_proj = nn.Linear(4 * d, d, bias=False)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(B, T, C)), self.dropout, self.training)
        x = x + F.dropout(self.fc_proj(F.gelu(self.fc(self.ln2(x)))), self.dropout, self.training)
        return x


class CharGPT(nn.Module):
    def __init__(self, vocab_size=128, ctx=256, d_model=256, n_layer=6, n_head=8, dropout=0.0):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(ctx, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)
        for n, p in self.named_parameters():  # GPT-2 style scaled residual projections
            if n.endswith("proj.weight") or n.endswith("fc_proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def fsdp_units(self):
        return list(self.blocks)

    def forward(self, input_ids, labels):
        B, T = input_ids.shape
        x = self.tok(input_ids) + self.pos(torch.arange(T, device=input_ids.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        acc = (logits.argmax(-1) == labels).float().mean()
        # per-batch mean loss; ppl/bpc are derived from the eval-mean loss in W&B (exp(loss), loss/ln2)
        return {"loss": loss, "metrics": {"acc": acc}, "logits": logits}


def build_model(cfg) -> nn.Module:
    from data import get_vocab_size
    kw = {"vocab_size": get_vocab_size(cfg)}
    kw.update(cfg.model_kwargs())
    return CharGPT(**kw)
