"""MODEL CONTRACT: build_model(cfg) -> nn.Module; forward(image, label) -> {"loss","metrics","logits"}.

Small ViT written by hand (patchify -> pre-norm transformer blocks -> mean-pool -> linear head).
Scale up via --model_args, e.g. '{"dim":768,"depth":12,"heads":12}'. fsdp_units() returns the
transformer blocks so FSDP2 shards/all-gathers block by block.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_ratio * dim)
        self.fc2 = nn.Linear(mlp_ratio * dim, dim)
        self.drop = drop

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.fc2(F.dropout(F.gelu(self.fc1(self.n2(x))), self.drop, self.training))


class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, dim=64, depth=4, heads=4, num_classes=3, in_chans=3):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_chans, dim, patch, patch)
        n = (img_size // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def fsdp_units(self):
        return list(self.blocks)

    def forward(self, image, label):
        x = self.patch_embed(image).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.norm(x).mean(1))
        loss = F.cross_entropy(logits, label)
        acc = (logits.argmax(-1) == label).float().mean()
        return {"loss": loss, "metrics": {"acc": acc}, "logits": logits}


def build_model(cfg) -> nn.Module:
    return ViT(**cfg.model_kwargs())
