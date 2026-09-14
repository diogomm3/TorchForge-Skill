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

import os
from typing import Any, Optional

import torch
from torch.utils import data as torch_data

# Fraction of the text used for validation (the tail, so no leakage).
VAL_FRACTION = 0.1

# Vocabulary of the most recently built datasets. The sample hooks receive
# only tensors, so they decode through this module-level table (filled by
# `build_datasets`, which every process calls).
_CHARS: list[str] = []


def read_text(cfg: Any) -> str:
    """Reads the corpus.

    Args:
        cfg: The project `Config`; uses `data_dir` and `data_args["file"]`.

    Returns:
        The text, or a small synthetic string if `data_args["synthetic"]`.
    """
    kwargs = cfg.data_kwargs()
    if kwargs.get("synthetic"):
        return "the quick brown fox jumps over the lazy dog. " * 400
    path = os.path.join(cfg.data_dir, kwargs.get("file", "input.txt"))
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def read_vocab(cfg: Any) -> list[str]:
    """Returns the sorted character vocabulary of the whole corpus.

    Args:
        cfg: The project `Config`.

    Returns:
        Sorted list of distinct characters; the index is the token id.
    """
    return sorted(set(read_text(cfg)))


class CharDataset(torch_data.Dataset):
    """Fixed-length windows over an encoded character stream.

    Attributes:
        ids: Long tensor with the whole split.
        ctx: Window length.
        stride: Distance between consecutive window starts.
        chars: Vocabulary (token id -> character).
    """

    def __init__(
        self, ids: torch.Tensor, chars: list[str], ctx: int, stride: int
    ) -> None:
        """Initializes the dataset.

        Args:
            ids: Encoded split, shape (n,).
            chars: Vocabulary.
            ctx: Window length.
            stride: Step between window starts.
        """
        self.ids, self.chars, self.ctx, self.stride = ids, chars, ctx, stride

    def __len__(self) -> int:
        return max(0, (len(self.ids) - self.ctx - 1) // self.stride + 1)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = index * self.stride
        window = self.ids[start:start + self.ctx + 1]
        return {"input_ids": window[:-1], "labels": window[1:]}

    def decode(self, ids: Any) -> str:
        """Maps token ids back to text.

        Args:
            ids: Iterable of token ids.

        Returns:
            The decoded string.
        """
        return "".join(self.chars[int(i)] for i in ids)


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the training and validation datasets.

    `data_args`: `ctx` (default 256), `stride` (default ctx // 2), `file`
    (default `input.txt` inside `data_dir`), `synthetic` (tiny fallback).

    Args:
        cfg: The project `Config`.

    Returns:
        A `(train_ds, val_ds)` tuple (last 10% of the text is validation).
    """
    kwargs = cfg.data_kwargs()
    ctx = int(kwargs.get("ctx", 256))
    stride = int(kwargs.get("stride", ctx // 2))
    text = read_text(cfg)
    chars = sorted(set(text))
    lookup = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([lookup[c] for c in text], dtype=torch.long)
    _CHARS[:] = chars
    cut = int(len(ids) * (1 - VAL_FRACTION))
    return (CharDataset(ids[:cut], chars, ctx, stride),
            CharDataset(ids[cut:], chars, ctx, ctx))


def _show(text: str) -> str:
    """Makes newlines visible in table cells.

    Args:
        text: Raw text.

    Returns:
        Text with newlines replaced by a visible marker.
    """
    return text.replace("\n", "\\n")


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds a W&B table of decoded input, target and argmax prediction.

    At step 0 (`outputs=None`) the prediction column is empty; the table then
    verifies tokenisation and the offset-by-one labels.

    Args:
        batch: CPU batch with `input_ids` and `labels`.
        outputs: CPU model outputs with `logits`, or None.
        n: Maximum number of rows.

    Returns:
        A dict with one `wandb.Table` under `samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    chars = _CHARS
    table = wandb.Table(columns=["idx", "input", "target", "argmax_pred"])
    pred = outputs["logits"].argmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["input_ids"]))):
        dec = lambda t: _show("".join(chars[int(c)] for c in t[:80]))
        table.add_data(i, dec(batch["input_ids"][i]), dec(batch["labels"][i]),
                       dec(pred[i]) if pred is not None else "")
    return {"samples": table}


def generate_samples(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    n: int,
    device: torch.device,
    new_tokens: int = 64,
    temperature: float = 0.8,
) -> dict[str, Any]:
    """Free-running generation from prompts taken from the batch.

    Runs on every rank (the wrapped forward may be collective). The running
    context is cropped to the model's last `ctx` tokens before each forward.

    Args:
        model: Wrapped model in eval mode, called only via `model(**inputs)`.
        batch: CPU batch; the first 32 characters of each row are prompts.
        n: Number of prompts (capped at 8).
        device: Device to run on.
        new_tokens: Characters to sample.
        temperature: Softmax temperature.

    Returns:
        A dict with a `wandb.Table` under `generations`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    count = min(n, 8, len(batch["input_ids"]))
    prompt_len = 32
    seq = batch["input_ids"][:count, :prompt_len].to(device)
    truth = batch["labels"][:count, prompt_len - 1:prompt_len - 1 + new_tokens]
    ctx = batch["input_ids"].shape[1]
    start = seq.shape[1]
    # Private generator: sampling must not consume the global RNG, or a run
    # that evaluates at a checkpoint step would diverge from one resumed there.
    rng = torch.Generator(device=device).manual_seed(0)
    for _ in range(new_tokens):
        window = seq[:, -ctx:]
        logits = model(input_ids=window, labels=window)["logits"]
        probs = torch.softmax(logits[:, -1].float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=rng)
        seq = torch.cat([seq, nxt], dim=1)
    seq = seq.cpu()
    table = wandb.Table(columns=["prompt", "sampled", "true_continuation"])
    chars = _CHARS
    for i in range(count):
        dec = lambda t: _show("".join(chars[int(c)] for c in t))
        table.add_data(dec(seq[i, :start]), dec(seq[i, start:]),
                       dec(truth[i]))
    return {"generations": table}


def dataset_summary(
    train_ds: CharDataset, val_ds: CharDataset
) -> dict[str, int]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes (windows and characters) and vocabulary size.
    """
    return {"train_windows": len(train_ds), "val_windows": len(val_ds),
            "train_chars": len(train_ds.ids), "val_chars": len(val_ds.ids),
            "vocab": len(train_ds.chars)}


def predictions(
    batch: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]
) -> list[dict[str, Any]]:
    """Turns one batch of outputs into per-window records.

    Args:
        batch: CPU batch with the labels.
        outputs: CPU model outputs containing `logits`.

    Returns:
        One dict per window with mean NLL and next-char accuracy.
    """
    logits = outputs["logits"].float()
    nll = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), batch["labels"], reduction="none").mean(1)
    acc = (logits.argmax(-1) == batch["labels"]).float().mean(1)
    return [{"nll": float(a), "acc": float(b)} for a, b in zip(nll, acc)]
