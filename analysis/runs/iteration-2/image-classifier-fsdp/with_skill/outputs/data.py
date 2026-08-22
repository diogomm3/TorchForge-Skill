"""Image-folder dataset and W&B sample hooks.

DATA CONTRACT
    `build_datasets(cfg) -> (train_ds, val_ds)` over
    `<data_dir>/images/<class_name>/*.png`. Items are
    `{"image": float CxHxW, "label": long}`, matching `ViT.forward`.
    `log_samples` logs image tables with true/predicted labels;
    `dataset_summary` records split sizes and class balance.

Images are read with PIL, kept in memory (the set is tiny; for a much
larger set switch `_load` to lazy per-item reads), normalised and
augmented with tensor ops only (no torchvision). The train/val split is a
deterministic stratified split, identical on every rank. Use
`--data_args '{"synthetic": true}'` for a fallback without files.
"""

import glob
import os
from typing import Any, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils import data as torch_data

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def _stats(device: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns normalisation mean and std shaped for CxHxW images.

    Args:
        device: Unused placeholder kept for symmetry; stats live on CPU.

    Returns:
        A `(mean, std)` tuple of tensors of shape (3, 1, 1).
    """
    del device
    return (torch.tensor(MEAN).view(3, 1, 1),
            torch.tensor(STD).view(3, 1, 1))


def _list_files(root: str) -> tuple[list[str], list[tuple[str, int]]]:
    """Lists image files with class indices.

    Args:
        root: Directory containing one sub-directory per class.

    Returns:
        `(class_names, [(path, class_index), ...])`, both sorted.

    Raises:
        FileNotFoundError: If no class directory with PNGs is found.
    """
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d)))
    items = []
    for index, name in enumerate(classes):
        for path in sorted(glob.glob(os.path.join(root, name, "*.png"))):
            items.append((path, index))
    if not items:
        raise FileNotFoundError(f"No <class>/*.png files under {root}.")
    return classes, items


class ImageFolder(torch_data.Dataset):
    """In-memory classification dataset over a subset of image files.

    Attributes:
        classes: Class names, indexed by label.
        images: uint8 tensor (n, 3, H, W).
        labels: Long tensor (n,).
        train: Whether random augmentation is applied.
    """

    def __init__(
        self, classes: list[str], items: list[tuple[str, int]], train: bool
    ) -> None:
        """Loads the images.

        Args:
            classes: Class names.
            items: `(path, label)` pairs of this split.
            train: Enables augmentation (random flip and shifted crop).
        """
        self.classes = classes
        self.train = train
        arrays = [np.asarray(Image.open(p).convert("RGB")) for p, _ in items]
        self.images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        self.labels = torch.tensor([label for _, label in items])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image = self.images[index].float() / 255.0
        if self.train:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
            # Random translation by up to 2 px with edge padding.
            pad = 2
            padded = torch.nn.functional.pad(
                image[None], (pad,) * 4, mode="replicate")[0]
            dy, dx = torch.randint(0, 2 * pad + 1, (2,)).tolist()
            image = padded[:, dy:dy + image.shape[1], dx:dx + image.shape[2]]
        mean, std = _stats()
        return {"image": (image - mean) / std, "label": self.labels[index]}


class SyntheticShapes(torch_data.Dataset):
    """Random-noise images with a class-dependent brightness offset.

    Attributes:
        classes: Class names.
        labels: Long tensor (n,).
        images: Float tensor (n, 3, 32, 32), already normalised.
    """

    def __init__(self, n: int, seed: int, num_classes: int = 3) -> None:
        """Generates the data.

        Args:
            n: Number of samples.
            seed: Generator seed.
            num_classes: Number of classes.
        """
        generator = torch.Generator().manual_seed(seed)
        self.classes = [f"class{i}" for i in range(num_classes)]
        self.labels = torch.randint(0, num_classes, (n,), generator=generator)
        noise = torch.randn(n, 3, 32, 32, generator=generator)
        self.images = noise * 0.3 + self.labels.view(-1, 1, 1, 1) - 1.0

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"image": self.images[index], "label": self.labels[index]}


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the training and validation datasets.

    Args:
        cfg: The project `Config`; uses `data_dir` and `data_args`
            (`synthetic`, `val_fraction`, `split_seed`).

    Returns:
        A `(train_ds, val_ds)` tuple.
    """
    kwargs = cfg.data_kwargs()
    if kwargs.get("synthetic", False):
        train_ds = SyntheticShapes(512, 0)
        _CLASS_NAMES[:] = train_ds.classes
        return train_ds, SyntheticShapes(128, 1)
    classes, items = _list_files(os.path.join(cfg.data_dir, "images"))
    rng = np.random.RandomState(kwargs.get("split_seed", 0))
    fraction = kwargs.get("val_fraction", 0.2)
    train_items, val_items = [], []
    for index in range(len(classes)):
        members = [it for it in items if it[1] == index]
        order = rng.permutation(len(members))
        n_val = max(1, int(round(len(members) * fraction)))
        val_items += [members[i] for i in order[:n_val]]
        train_items += [members[i] for i in order[n_val:]]
    # Recorded here (runs on every rank) so `log_samples` can name classes.
    _CLASS_NAMES[:] = classes
    return (ImageFolder(classes, train_items, train=True),
            ImageFolder(classes, val_items, train=False))


def _to_array(image: torch.Tensor) -> np.ndarray:
    """Denormalises and upscales an image for display.

    Args:
        image: Normalised CxHxW tensor.

    Returns:
        HxWx3 float array in [0, 1], upscaled 4x so 32 px images are visible.
    """
    mean, std = _stats()
    pixels = (image * std + mean).clamp(0, 1)
    pixels = pixels.repeat_interleave(4, 1).repeat_interleave(4, 2)
    return pixels.permute(1, 2, 0).numpy()


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds a W&B table of images, labels and predictions.

    Args:
        batch: CPU batch dict with `image` and `label`.
        outputs: CPU model outputs with `logits`, or None before any
            prediction exists (raw augmented inputs are shown).
        n: Maximum number of rows.

    Returns:
        A dict with a `wandb.Table` under `samples` and, when predictions
        exist, a list of captioned `wandb.Image` under `sample_images`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    names = _class_names()
    columns = ["idx", "image", "label", "pred", "correct", "confidence",
               "probs"]
    table = wandb.Table(columns=columns)
    images = []
    if outputs is not None:
        probs = outputs["logits"].float().softmax(-1)
    for i in range(min(n, len(batch["label"]))):
        true = names[int(batch["label"][i])]
        image = wandb.Image(_to_array(batch["image"][i]))
        if outputs is None:
            table.add_data(i, image, true, "", False, 0.0, "")
            continue
        top = int(probs[i].argmax())
        prob_text = ", ".join(
            f"{names[c]}={probs[i][c]:.2f}" for c in range(len(names)))
        table.add_data(i, image, true, names[top], top == int(
            batch["label"][i]), float(probs[i][top]), prob_text)
        images.append(wandb.Image(
            _to_array(batch["image"][i]),
            caption=f"true={true} pred={names[top]} "
                    f"({float(probs[i][top]):.2f})"))
    out: dict[str, Any] = {"samples": table}
    if images:
        out["sample_images"] = images
    return out


_CLASS_NAMES: list[str] = []


def _class_names() -> list[str]:
    """Returns the class names recorded by `build_datasets`.

    Returns:
        Class names, or generic `class<i>` names before they are known.
    """
    return _CLASS_NAMES or [f"class{i}" for i in range(3)]


def dataset_summary(
    train_ds: Any, val_ds: Any
) -> dict[str, Any]:
    """Summarises the datasets.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes, class names and per-class counts.
    """
    counts = {
        name: int((train_ds.labels == i).sum())
        for i, name in enumerate(train_ds.classes)}
    return {"train_size": len(train_ds), "val_size": len(val_ds),
            "classes": list(train_ds.classes), "train_class_counts": counts}
