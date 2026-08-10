"""Datasets and W&B sample hooks. Replace the bodies, keep the signatures.

DATA CONTRACT
    `build_datasets(cfg) -> (train_ds, val_ds)`
        Map-style torch `Dataset`s (they have `__len__`). Each item is a dict
        of tensors whose keys match the model's `forward` keyword arguments.
        The default collate stacks them. Define a module-level `collate_fn`
        to override it (optional).

    `log_samples(batch, outputs, n) -> dict`   (optional, strongly advised)
        Returns `{name: wandb media or wandb.Table}` that makes samples
        inspectable in W&B. `batch` is the CPU batch dict; `outputs` is the
        model's output dict on CPU, or None when called on raw training data
        before any prediction exists (step 0).

    `generate_samples(model, batch, n, device) -> dict`   (optional)
        Required in spirit for language models, seq2seq, VAEs and diffusion,
        where teacher-forced predictions say little and real generations
        matter. `model` is the wrapped (DDP/FSDP) module in eval mode under
        `torch.no_grad()`: call ONLY `model(**inputs)` and never custom methods
        such as `model.generate`, which would bypass the wrapper. It executes
        on EVERY rank (an FSDP forward is collective); only rank 0's return
        value is logged. Keep it short (<= ~64 new tokens, n <= 8 prompts).

    `predictions(batch, outputs) -> list[dict]`   (optional)
        Used by `infer.py`: one JSON-serialisable dict per example in the CPU
        `batch` (for example the label, the predicted class and its score).
        Written to `inference/predictions.jsonl`.

    `dataset_summary(train_ds, val_ds) -> dict`   (optional)
        Small JSON-able dict (sizes, class balance, vocabulary size, ...)
        stored in the W&B summary.

Streaming / `IterableDataset` data does not fit the `DistributedSampler` path;
see references/model_types.md ("Large streaming datasets") before using it.

External libraries may be used here only to READ data files (for example PIL
for images, pandas for CSV). Datasets, transforms and tokenizers that bring
model weights or pre-trained components are not allowed.
"""

from typing import Any, Optional

import torch
from torch.utils import data as torch_data


class SyntheticBlobs(torch_data.Dataset):
    """Gaussian blobs, one per class: learnable within a few steps.

    The class centres come from a FIXED generator shared by every split; only
    the samples depend on `seed`. (Different centres per split would make the
    validation set unlearnable.)

    Attributes:
        centers: Tensor (num_classes, in_dim) with the class centres.
        y: Integer labels, shape (n,).
        x: Features, shape (n, in_dim).
    """

    def __init__(
        self, n: int = 4096, in_dim: int = 32, num_classes: int = 4,
        seed: int = 0,
    ) -> None:
        """Generates the dataset.

        Args:
            n: Number of samples.
            in_dim: Feature dimension.
            num_classes: Number of classes.
            seed: Seed of the per-split sample generator.
        """
        fixed = torch.Generator().manual_seed(1234)
        self.centers = torch.randn(num_classes, in_dim, generator=fixed) * 2
        generator = torch.Generator().manual_seed(seed)
        self.y = torch.randint(0, num_classes, (n,), generator=generator)
        noise = torch.randn(n, in_dim, generator=generator)
        self.x = self.centers[self.y] + noise

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[index], "y": self.y[index]}


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the training and validation datasets.

    Args:
        cfg: The project `Config`; uses `data_args`.

    Returns:
        A `(train_ds, val_ds)` tuple.
    """
    kwargs = cfg.data_kwargs()
    return SyntheticBlobs(seed=0, **kwargs), SyntheticBlobs(
        n=512, seed=1, **kwargs)


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds a W&B table of inputs, labels and predictions.

    Args:
        batch: CPU batch dict with keys `x` and `y`.
        outputs: CPU model outputs with `logits`, or None before any
            prediction exists.
        n: Maximum number of rows.

    Returns:
        A dict with one `wandb.Table` under the key `samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    table = wandb.Table(columns=["idx", "label", "pred", "x[:4]"])
    pred = outputs["logits"].argmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["y"]))):
        head = [round(v, 2) for v in batch["x"][i][:4].tolist()]
        table.add_data(i, int(batch["y"][i]),
                       int(pred[i]) if pred is not None else -1, str(head))
    return {"samples": table}


def dataset_summary(
    train_ds: SyntheticBlobs, val_ds: SyntheticBlobs
) -> dict[str, int]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes and the number of classes.
    """
    return {"train_size": len(train_ds), "val_size": len(val_ds),
            "num_classes": int(train_ds.y.max()) + 1}


def predictions(
    batch: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]
) -> list[dict[str, Any]]:
    """Turns one batch of model outputs into per-example records.

    Args:
        batch: CPU batch dict with the labels.
        outputs: CPU model outputs containing `logits`.

    Returns:
        One dict per example with the true label, prediction and confidence.
    """
    probs = torch.softmax(outputs["logits"].float(), dim=-1)
    confidence, predicted = probs.max(dim=-1)
    return [{"label": int(y), "pred": int(p), "confidence": float(c)}
            for y, p, c in zip(batch["y"], predicted, confidence)]
