"""DATA CONTRACT: build_datasets(cfg) -> (train, val); log_samples; dataset_summary.

Reads data/images/<class_name>/*.png (classes = sorted subfolder names). Everything is
loaded into memory as uint8 (tiny images). Deterministic stratified 85/15 split.
data_args: {"val_frac":0.15, "augment":true, "synthetic":false}
Items: {"image": 3x32x32 float normalised, "label": long}.
"""
import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset

MEAN, STD = 0.5, 0.5


def _scan(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    return classes, {c: sorted(glob.glob(os.path.join(root, c, "*.png"))) for c in classes}


class ImgDS(Dataset):
    def __init__(self, imgs, labels, classes, augment=False):
        self.imgs, self.labels, self.classes, self.augment = imgs, labels, classes, augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        if self.augment and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return {"image": (x - MEAN) / STD, "label": torch.tensor(int(self.labels[i]))}


def build_datasets(cfg):
    kw = cfg.data_kwargs()
    val_frac, augment = kw.get("val_frac", 0.15), kw.get("augment", True)
    if kw.get("synthetic"):
        classes = ["a", "b", "c"]
        def mk(n):
            y = np.random.RandomState(n).randint(0, 3, n)
            x = (np.random.RandomState(n + 1).rand(n, 32, 32, 3) * 80).astype(np.uint8)
            x[:, :, :, :] += (y[:, None, None, None] * 60).astype(np.uint8)
            return x, y
        (xt, yt), (xv, yv) = mk(256), mk(64)
        _CLASSES[0] = classes
        return ImgDS(xt, yt, classes, augment), ImgDS(xv, yv, classes)
    from PIL import Image
    classes, files = _scan(cfg.data_dir)
    tr_i, tr_l, va_i, va_l = [], [], [], []
    rng = np.random.RandomState(0)
    for ci, c in enumerate(classes):
        fs = files[c]
        perm = rng.permutation(len(fs))
        nval = max(1, int(round(len(fs) * val_frac)))
        for rank, j in enumerate(perm):
            img = np.asarray(Image.open(fs[j]).convert("RGB"))
            tgt_i, tgt_l = (va_i, va_l) if rank < nval else (tr_i, tr_l)
            tgt_i.append(img); tgt_l.append(ci)
    _CLASSES[0] = classes
    return (ImgDS(np.stack(tr_i), np.array(tr_l), classes, augment),
            ImgDS(np.stack(va_i), np.array(va_l), classes))


def log_samples(batch, outputs, n=16):
    import wandb
    classes = _CLASSES[0]
    imgs = (batch["image"][:n] * STD + MEAN).clamp(0, 1)
    cols = ["image", "label", "pred", "confidence", "correct", "probs"]
    table = wandb.Table(columns=cols)
    probs = outputs["logits"].float().softmax(-1) if outputs is not None else None
    ims = []
    for i in range(imgs.shape[0]):
        lab = classes[int(batch["label"][i])]
        im = wandb.Image(imgs[i].permute(1, 2, 0).numpy(), caption=lab)
        if probs is None:
            table.add_data(im, lab, "", 0.0, False, "")
        else:
            p = int(probs[i].argmax())
            table.add_data(im, lab, classes[p], float(probs[i, p]), p == int(batch["label"][i]),
                           ", ".join(f"{c}={float(q):.2f}" for c, q in zip(classes, probs[i])))
            ims.append(wandb.Image(imgs[i].permute(1, 2, 0).numpy(),
                                   caption=f"true={lab} pred={classes[p]} ({float(probs[i, p]):.2f})"))
    out = {"samples": table}
    if ims:
        out["prediction_images"] = ims
    else:
        out["input_images"] = [wandb.Image(imgs[i].permute(1, 2, 0).numpy(), caption=classes[int(batch["label"][i])])
                               for i in range(imgs.shape[0])]
    return out


_CLASSES = [[]]


def dataset_summary(train_ds, val_ds):
    cnt = lambda ds: {c: int((ds.labels == i).sum()) for i, c in enumerate(ds.classes)}
    return {"train_size": len(train_ds), "val_size": len(val_ds), "classes": train_ds.classes,
            "train_class_counts": cnt(train_ds), "val_class_counts": cnt(val_ds)}
