import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageFolderDataset(Dataset):
    """data/images/<class>/*.png -> (float tensor CxHxW normalized, label). Decoded once into RAM."""

    def __init__(self, items, classes, size=32, train=False, mean=None, std=None):
        self.classes, self.train, self.size = classes, train, size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.paths = [p for p, _ in items]
        self.labels = torch.tensor([y for _, y in items], dtype=torch.long)
        self.images = torch.stack([self._load(p) for p in self.paths])  # uint8 N,3,H,W

    def _load(self, p):
        im = Image.open(p).convert("RGB")
        if im.size != (self.size, self.size):
            im = im.resize((self.size, self.size), Image.BILINEAR)
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)

    def __len__(self):
        return len(self.labels)

    def normalize(self, x_uint8):
        return (x_uint8.float() / 255 - self.mean) / self.std

    def __getitem__(self, i):
        x = self.images[i]
        if self.train:  # light aug: random shift of up to 2px
            x = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="constant", value=0)
            dx, dy = random.randint(0, 4), random.randint(0, 4)
            x = x[:, dy:dy + self.size, dx:dx + self.size]
        return self.normalize(x), self.labels[i]


def scan(root):
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = [(p, ci) for ci, c in enumerate(classes) for p in sorted((root / c).glob("*.png"))]
    return classes, items


def build_datasets(root, val_frac=0.2, seed=0, size=32):
    classes, items = scan(root)
    rng = random.Random(seed)
    tr, va = [], []
    for ci in range(len(classes)):  # stratified split
        its = [it for it in items if it[1] == ci]
        rng.shuffle(its)
        k = max(1, int(len(its) * val_frac))
        va += its[:k]
        tr += its[k:]
    # channel stats from the train split only
    arr = torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((size, size)))) for p, _ in tr]).float() / 255
    mean, std = arr.mean((0, 1, 2)).tolist(), arr.std((0, 1, 2)).clamp_min(1e-3).tolist()
    return (ImageFolderDataset(tr, classes, size, True, mean, std),
            ImageFolderDataset(va, classes, size, False, mean, std), classes)
