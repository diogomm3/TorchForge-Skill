"""Dataset for data/images/<class>/*.png with a deterministic stratified split."""
import glob, os, random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
STD = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def scan(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    items = [(p, i) for i, c in enumerate(classes) for p in sorted(glob.glob(os.path.join(root, c, "*.png")))]
    return classes, items


def split(items, val_frac=0.2, seed=0):
    """Stratified: same split on every rank/run."""
    rng = random.Random(seed)
    tr, va = [], []
    for c in sorted({y for _, y in items}):
        xs = [it for it in items if it[1] == c]
        rng.shuffle(xs)
        k = max(1, int(len(xs) * val_frac))
        va += xs[:k]; tr += xs[k:]
    return tr, va


class ImageFolderPNG(Dataset):
    def __init__(self, items, train=False):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
        if self.train:  # light aug: random shift by up to 2px (pad+crop)
            x = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="replicate")
            dx, dy = random.randint(0, 4), random.randint(0, 4)
            x = x[:, dy:dy + 32, dx:dx + 32]
        return (x - MEAN) / STD, y


def denorm(x):
    return (x * STD.to(x.device) + MEAN.to(x.device)).clamp(0, 1)
