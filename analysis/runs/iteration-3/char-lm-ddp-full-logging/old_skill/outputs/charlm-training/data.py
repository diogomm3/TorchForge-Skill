"""Character-level dataset over a single text file, plus W&B sample hooks.

The vocabulary is the sorted set of characters of `<data_dir>/input.txt`
(native tokenizer, no external library). The text is split 90/10 into
contiguous train/val parts; an item is a window of `ctx` characters with
labels shifted by one. `build_datasets` also sets `cfg.model_args["vocab"]`
and `["ctx"]` so the model matches the data.

DATA CONTRACT: see the template; `generate_samples` is provided because this
is a language model.

Use `--data_args '{"synthetic": true}'` for a random-text fallback when the
file is unavailable.
"""

import os
from typing import Any, Optional

import torch
from torch.utils import data as torch_data

_ITOS: list[str] = []


class CharWindows(torch_data.Dataset):
    """Sliding windows over an encoded character stream.

    Attributes:
        ids: Long tensor of character ids.
        ctx: Window length.
    """

    def __init__(self, ids: torch.Tensor, ctx: int) -> None:
        """Stores the stream.

        Args:
            ids: 1-D long tensor of character ids.
            ctx: Window length.
        """
        self.ids = ids
        self.ctx = ctx

    def __len__(self) -> int:
        return len(self.ids) - self.ctx - 1

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        chunk = self.ids[index:index + self.ctx + 1]
        return {"input_ids": chunk[:-1], "labels": chunk[1:]}


def decode(ids: list[int]) -> str:
    """Converts ids to text.

    Args:
        ids: Character ids.

    Returns:
        The decoded string (unknown ids become `?`).
    """
    return "".join(_ITOS[i] if i < len(_ITOS) else "?" for i in ids)


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Reads the text file and builds train and validation datasets.

    Args:
        cfg: The project `Config`; uses `data_dir`, `data_args` (`file`,
            `val_frac`, `synthetic`) and `model_args["ctx"]`.

    Returns:
        A `(train_ds, val_ds)` tuple.

    Raises:
        FileNotFoundError: If the text file is missing and `synthetic` is
            not set.
    """
    args = cfg.data_kwargs()
    ctx = int(cfg.model_kwargs().get("ctx", 256))
    path = os.path.join(cfg.data_dir, args.get("file", "input.txt"))
    if args.get("synthetic"):
        gen = torch.Generator().manual_seed(0)
        text = "".join(chr(97 + int(i))
                       for i in torch.randint(0, 26, (20000,), generator=gen))
    else:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    chars = sorted(set(text))
    _ITOS[:] = chars
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(len(ids) * (1 - float(args.get("val_frac", 0.1))))
    # Mutating model_args here is deliberate: the vocab size is data-derived.
    model_args = cfg.model_kwargs()
    model_args["vocab"] = len(chars)
    import json  # pylint: disable=import-outside-toplevel
    cfg.model_args = json.dumps(model_args)
    return CharWindows(ids[:split], ctx), CharWindows(ids[split:], ctx)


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
    """Builds a W&B table of input, target and argmax prediction text.

    Args:
        batch: CPU batch with `input_ids` and `labels`.
        outputs: CPU model outputs with `logits`, or None at step 0.
        n: Maximum number of rows.

    Returns:
        A dict with one `wandb.Table` under `samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    table = wandb.Table(columns=["idx", "input", "target", "argmax_pred"])
    pred = outputs["logits"].argmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["input_ids"]))):
        table.add_data(
            i, _show(decode(batch["input_ids"][i][:120].tolist())),
            _show(decode(batch["labels"][i][:120].tolist())),
            _show(decode(pred[i][:120].tolist())) if pred is not None
            else "")
    return {"samples": table}


def generate_samples(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    n: int,
    device: torch.device,
    new_tokens: int = 64,
    temperature: float = 0.8,
) -> dict[str, Any]:
    """Samples continuations of prompts taken from the batch.

    Calls only `model(input_ids=x)["logits"]` so it works through DDP/FSDP
    wrappers, and crops the running context to the last `ctx` tokens.

    Args:
        model: Wrapped model in eval mode (under `torch.no_grad()`).
        batch: CPU batch; the first 32 characters of each row are prompts.
        n: Number of prompts (capped at 8).
        device: Device to run on.
        new_tokens: Characters to generate.
        temperature: Sampling temperature.

    Returns:
        A dict with a `wandb.Table` under `generations`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    n = min(n, 8, len(batch["input_ids"]))
    ctx = batch["input_ids"].shape[1]
    prompt_len = 32
    seq = batch["input_ids"][:n, :prompt_len].to(device)
    truth = batch["labels"][:n, prompt_len - 1:prompt_len - 1 + new_tokens]
    gen = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(new_tokens):
        logits = model(input_ids=seq[:, -ctx:])["logits"][:, -1].float()
        probs = torch.softmax(logits / temperature, dim=-1).cpu()
        nxt = torch.multinomial(probs, 1, generator=gen).to(device)
        seq = torch.cat([seq, nxt], dim=1)
    table = wandb.Table(columns=["prompt", "generated", "true_continuation"])
    for i in range(n):
        table.add_data(
            _show(decode(seq[i, :prompt_len].tolist())),
            _show(decode(seq[i, prompt_len:].tolist())),
            _show(decode(truth[i].tolist())))
    return {"generations": table}


def dataset_summary(
    train_ds: CharWindows, val_ds: CharWindows
) -> dict[str, int]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes (in characters) and vocabulary size.
    """
    return {"train_chars": len(train_ds.ids), "val_chars": len(val_ds.ids),
            "vocab_size": len(_ITOS)}
