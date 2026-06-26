"""Character-level text dataset and W&B sample hooks.

Reads `<data_dir>/<file>` (default `input.txt`), builds a sorted character
vocabulary natively (no external tokenizer), splits the text 90/10 into
train/validation and serves fixed-length windows
`{"input_ids": x[i:i+ctx], "labels": x[i+1:i+ctx+1]}`.

Data args (`--data_args` JSON): `file`, `ctx`, `val_frac`, `stride`,
`synthetic` (random text fallback when the file is unavailable).
"""

import os
from typing import Any, Optional

import torch
from torch import nn
from torch.utils import data as torch_data


class CharTokenizer:
    """Maps characters to ids and back.

    Attributes:
        chars: Sorted list of the distinct characters.
        stoi: Character to id.
    """

    def __init__(self, text: str) -> None:
        """Builds the vocabulary.

        Args:
            text: Corpus the vocabulary is taken from.
        """
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def encode(self, text: str) -> torch.Tensor:
        """Encodes text.

        Args:
            text: String whose characters are all in the vocabulary.

        Returns:
            Long tensor of ids.
        """
        return torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

    def decode(self, ids: list[int]) -> str:
        """Decodes ids.

        Args:
            ids: Token ids.

        Returns:
            The string (ids outside the vocabulary become `?`).
        """
        return "".join(
            self.chars[i] if i < len(self.chars) else "?" for i in ids)


class CharWindows(torch_data.Dataset):
    """Fixed-length windows over an encoded corpus.

    Attributes:
        ids: Encoded corpus, shape (n,).
        ctx: Window length.
        stride: Distance between consecutive window starts.
    """

    def __init__(self, ids: torch.Tensor, ctx: int, stride: int) -> None:
        """Initializes the dataset.

        Args:
            ids: Encoded corpus.
            ctx: Window length.
            stride: Distance between window starts.
        """
        self.ids = ids
        self.ctx = ctx
        self.stride = stride

    def __len__(self) -> int:
        return max(0, (len(self.ids) - self.ctx - 1) // self.stride + 1)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = index * self.stride
        chunk = self.ids[start:start + self.ctx + 1]
        return {"input_ids": chunk[:-1], "labels": chunk[1:]}


_TOKENIZER: Optional[CharTokenizer] = None


def _load_text(cfg: Any, kwargs: dict[str, Any]) -> str:
    """Reads the corpus (or random text in synthetic mode).

    Args:
        cfg: Project config (`data_dir`).
        kwargs: Parsed `data_args`.

    Returns:
        The corpus text.
    """
    if kwargs.get("synthetic"):
        generator = torch.Generator().manual_seed(0)
        letters = "abcdefghij klm\n"
        picks = torch.randint(0, len(letters), (20000,), generator=generator)
        return "".join(letters[i] for i in picks.tolist())
    path = os.path.join(cfg.data_dir, kwargs.get("file", "input.txt"))
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the training and validation datasets.

    Args:
        cfg: The project `Config`; uses `data_dir`, `data_args` and
            `model_args["vocab"]`.

    Returns:
        A `(train_ds, val_ds)` tuple.

    Raises:
        ValueError: If the corpus has more distinct characters than the
            model's `vocab`.
    """
    global _TOKENIZER  # pylint: disable=global-statement
    kwargs = cfg.data_kwargs()
    ctx = int(cfg.model_kwargs().get("ctx", 256))
    text = _load_text(cfg, kwargs)
    _TOKENIZER = CharTokenizer(text)
    vocab = int(cfg.model_kwargs().get("vocab", 64))
    if len(_TOKENIZER.chars) > vocab:
        raise ValueError(
            f"{len(_TOKENIZER.chars)} distinct characters > vocab {vocab}; "
            "raise model_args.vocab.")
    ids = _TOKENIZER.encode(text)
    split = int(len(ids) * (1.0 - float(kwargs.get("val_frac", 0.1))))
    stride = int(kwargs.get("stride", ctx))
    return (CharWindows(ids[:split], ctx, stride),
            CharWindows(ids[split:], ctx, stride))


def _show(ids: list[int]) -> str:
    """Decodes ids with visible newlines.

    Args:
        ids: Token ids.

    Returns:
        Decoded text with newlines shown as a return-arrow glyph.
    """
    assert _TOKENIZER is not None
    return _TOKENIZER.decode(ids).replace("\n", "\u21b5")


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds a W&B table of input, target and teacher-forced prediction.

    Args:
        batch: CPU batch dict with `input_ids` and `labels`.
        outputs: CPU model outputs with `logits`, or None at step 0.
        n: Maximum number of rows.

    Returns:
        A dict with one `wandb.Table` under the key `samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    table = wandb.Table(columns=["idx", "input", "target", "argmax_pred",
                                 "char_acc"])
    pred = outputs["logits"].argmax(-1) if outputs is not None else None
    for i in range(min(n, len(batch["input_ids"]))):
        x = batch["input_ids"][i][:96].tolist()
        y = batch["labels"][i][:96].tolist()
        if pred is None:
            table.add_data(i, _show(x), _show(y), "", -1.0)
        else:
            p = pred[i][:96]
            acc = float((p == batch["labels"][i][:96]).float().mean())
            table.add_data(i, _show(x), _show(y), _show(p.tolist()), acc)
    return {"samples": table}


def generate_samples(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    n: int,
    device: torch.device,
    prompt_len: int = 32,
    new_tokens: int = 64,
    temperature: float = 0.8,
) -> dict[str, Any]:
    """Samples continuations of validation prompts (runs on every rank).

    Only `model(input_ids=...)["logits"]` is called, so it works through the
    DDP/FSDP wrappers. Sampling uses a local generator so the global RNG
    state of training is untouched and all ranks stay in sync.

    Args:
        model: The wrapped model in eval mode.
        batch: CPU batch dict with `input_ids` and `labels`.
        n: Number of prompts (capped at 8).
        device: Device to run on.
        prompt_len: Prompt length in characters.
        new_tokens: Characters to generate.
        temperature: Softmax temperature.

    Returns:
        A dict with one `wandb.Table` under the key `generations`.
    """
    import wandb  # pylint: disable=import-outside-toplevel

    count = min(n, 8, len(batch["input_ids"]))
    prompts = batch["input_ids"][:count, :prompt_len].to(device)
    truth = batch["labels"][:count, prompt_len - 1:prompt_len - 1 + new_tokens]
    generator = torch.Generator(device="cpu").manual_seed(0)
    seq = prompts
    for _ in range(new_tokens):
        # Crop to the context window (= batch length) so positional
        # embeddings are never indexed past `ctx`.
        window = seq[:, -batch["input_ids"].shape[1]:]
        logits = model(input_ids=window)["logits"][:, -1].float().cpu()
        probs = torch.softmax(logits / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).to(device)
        seq = torch.cat([seq, nxt], dim=1)
    table = wandb.Table(columns=["prompt", "sampled", "true_continuation"])
    for i in range(count):
        table.add_data(_show(prompts[i].tolist()),
                       _show(seq[i, prompt_len:].tolist()),
                       _show(truth[i].tolist()))
    return {"generations": table}


def dataset_summary(
    train_ds: CharWindows, val_ds: CharWindows
) -> dict[str, Any]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with split sizes, context length and the vocabulary.
    """
    assert _TOKENIZER is not None
    return {"train_windows": len(train_ds), "val_windows": len(val_ds),
            "ctx": train_ds.ctx, "vocab_chars": "".join(_TOKENIZER.chars)
            .replace("\n", "\\n"), "vocab_size": len(_TOKENIZER.chars)}
