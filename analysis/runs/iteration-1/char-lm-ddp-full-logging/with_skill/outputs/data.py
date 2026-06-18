"""Character-level data over a single text file (input.txt).

Vocab = sorted set of characters in the file (stored implicitly; deterministic).
Split: last `val_frac` of the text is validation. Items are sliding windows:
  input_ids = text[i:i+ctx], labels = text[i+1:i+ctx+1]   (offset-by-one next-char targets)
data_args (JSON): {"file": "input.txt", "ctx": 256, "val_frac": 0.1, "synthetic": false}
"""
import os
from functools import lru_cache

import torch
from torch.utils.data import Dataset


_CHARS = [None]


def _opts(cfg):
    o = {"file": "input.txt", "ctx": 256, "val_frac": 0.1, "synthetic": False}
    o.update(cfg.data_kwargs())
    return o


@lru_cache(maxsize=2)
def _load(path, synthetic):
    if synthetic or not os.path.exists(path):
        if not synthetic:
            raise FileNotFoundError(f"{path} not found (use --data_args '{{\"synthetic\": true}}' for a fake corpus)")
        text = ("the quick brown fox jumps over the lazy dog. " * 400)
    else:
        text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return ids, chars


def _path(cfg, o):
    return o["file"] if os.path.isabs(o["file"]) else os.path.join(cfg.data_dir, o["file"])


def get_vocab_size(cfg):
    o = _opts(cfg)
    return len(_load(_path(cfg, o), o["synthetic"])[1])


class CharWindows(Dataset):
    def __init__(self, ids, ctx, chars):
        self.ids, self.ctx, self.chars = ids, ctx, chars

    def __len__(self):
        return len(self.ids) - self.ctx - 1

    def __getitem__(self, i):
        return {"input_ids": self.ids[i:i + self.ctx], "labels": self.ids[i + 1:i + self.ctx + 1]}


def build_datasets(cfg):
    o = _opts(cfg)
    ids, chars = _load(_path(cfg, o), o["synthetic"])
    _CHARS[0] = chars
    cut = int(len(ids) * (1 - o["val_frac"]))
    return CharWindows(ids[:cut], o["ctx"], chars), CharWindows(ids[cut:], o["ctx"], chars)


def _dec(ids, chars):
    return "".join(chars[int(i)] for i in ids).replace("\n", "\\n")


def log_samples(batch, outputs, n=8):
    """Table: context tail | target next chars | model argmax (teacher-forced). Step 0: raw inputs only."""
    import wandb
    chars = _CHARS[0]
    table = wandb.Table(columns=["idx", "input (last 60)", "target (last 60)", "pred (last 60)", "tok_acc"])
    pred = outputs["logits"].argmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["input_ids"]))):
        x, y = batch["input_ids"][i], batch["labels"][i]
        p = pred[i] if pred is not None else None
        table.add_data(i, _dec(x[-60:], chars), _dec(y[-60:], chars),
                       _dec(p[-60:], chars) if p is not None else "",
                       float((p == y).float().mean()) if p is not None else -1.0)
    return {"samples": table}



def dataset_summary(train_ds, val_ds):
    return {"train_windows": len(train_ds), "val_windows": len(val_ds), "vocab_size": len(train_ds.chars),
            "ctx": train_ds.ctx, "vocab": "".join(train_ds.chars).replace("\n", "\\n")}
