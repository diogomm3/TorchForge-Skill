# Project conventions (fixed, not negotiable per run)

These rules exist so that two runs of this skill never produce different implementations of the same thing.
They are enforced mechanically by `check_conventions.py` (copied into every project); a project is not finished
until it prints `0 convention violation(s)`. Contents:

1. Native code only (no external model code)
2. One attention implementation, one flag
3. Google Python style
4. Reproducibility rules
5. What the checker enforces

## 1. Native code only

**Rule:** model code imports only the standard library, `torch`, `numpy`, and the project's own modules. Never import
model architectures, layers, kernels, pretrained-model hubs or training frameworks from other libraries.

| Allowed | Not allowed (examples) |
|---|---|
| `torch`, `torch.nn`, `torch.nn.functional`, `torch.distributed.*` | `torchvision.models`, `timm`, `monai`, `transformers`, `diffusers`, `segmentation_models_pytorch` |
| `numpy`, standard library | `flash_attn`, `xformers`, `einops` (write the reshape yourself) |
| `wandb` (logging only) | `lightning`, `pytorch_lightning`, `accelerate`, `deepspeed`, `fairscale` |
| `PIL`, `pandas`, `yaml`, `matplotlib` in `data.py`/logging code, only to read files or draw plots | `from_pretrained(...)`, `torch.hub.load(...)`, downloading model code or weights at run time |

**Using other libraries as a reference is encouraged, importing them is not.** Look at how torchvision builds a
ResNet, how MONAI builds a UNet, how `transformers` builds a GPT block; understand the structure, then write the
module yourself in `model.py` with the project's docstring/type conventions. Add one line to the class docstring such
as "Structure follows torchvision's `resnet.py` (read for reference; not imported)."

**Pretrained weights** are allowed, pretrained code is not: re-implement the architecture, load a local weights file
with an explicit key mapping, and assert that nothing is missing or unexpected (`references/model_types.md` section 11).

**Tokenizers / datasets libraries:** native by default (character/byte vocabulary, or a small BPE written in the
project). An external tokenizer or dataset library requires the user's explicit approval, recorded in the README.

If the user explicitly asks for an exception, tell them it conflicts with this convention and ask them to confirm
in writing; then record the exception in the README under "Conventions" and add the module to the allowlist in
`check_conventions.py` (one line, with a comment saying who approved it). Never add exceptions on your own.

## 2. One attention implementation, one flag

- Every attention layer is an instance of `attention.Attention` (self-attention, causal self-attention, or
  cross-attention via `cross=True`). Direct calls to `F.scaled_dot_product_attention` or `nn.MultiheadAttention`
  outside `attention.py` are rejected by the checker.
- Every construction passes `use_flash=cfg.use_flash_attention` explicitly (the checker rejects a missing
  `use_flash=`). The single switch is the `--use_flash_attention true|false` config flag (default `true`).
- `true`: PyTorch's own flash backend (`SDPBackend.FLASH_ATTENTION`) is forced. If it cannot serve the call
  (fp32 on CUDA, unsupported head dimension, arbitrary mask) PyTorch raises; there is **no silent fallback**, because a
  run must not change implementation behind the user's back. `train.py` additionally refuses fp32 + flash on CUDA at
  start-up with an actionable message.
- `false`: an explicit `softmax(QK^T/sqrt(d))V` reference implementation (float32 softmax) that supports arbitrary boolean
  masks. Use it for debugging, for padding masks, and for hardware without flash support.
- The `flash-attn` pip package is **not** used (it is external code); "flash attention" here means the flash backend that
  ships inside PyTorch.
- `smoke_test.py` check 6 runs the model with the flag on and off and compares the attention outputs layer by layer, so
  the two paths are proven equivalent for the actual model on the actual hardware.
- Padding masks: the flash path takes only `is_causal` or no mask. For variable-length text either bucket/pack to equal
  lengths (keeps flash on) or use `use_flash_attention=false` with `attn_mask`.

## 3. Google Python style

Follow the Google Python Style Guide (https://google.github.io/styleguide/pyguide.html). The parts the checker enforces,
and the rest the author must follow:

**Module docstring** at the top of every file: one-line summary, blank line, description, usage/example if useful.

**Function / method docstring** (every one, public or private, except dunder methods other than `__init__`):

```python
def evaluate(model: nn.Module, loader: DataLoader, max_batches: int = 0) -> dict[str, float]:
    """Evaluates a model on a loader.

    One-paragraph description when the one-liner is not enough: what it does, important
    behaviour, side effects, collective-communication requirements.

    Args:
        model: The model to evaluate.
        loader: Validation loader.
        max_batches: Stop after this many batches; 0 means all.

    Returns:
        Mapping from metric name to mean value.

    Raises:
        ValueError: If `loader` is empty.
    """
```

- First line: a short imperative/descriptive sentence ending in a period.
- `Args:` lists every parameter (except `self`/`cls`) as `name: description.`; continuation lines are indented by 4.
- `Returns:` whenever a value is returned (properties are exempt: describe them like attributes);
  `Yields:` for generators; `Raises:` whenever the function raises explicitly.
- `__init__` documents its `Args:`; the class docstring documents public `Attributes:`.

**Class docstring:** summary line, description, `Attributes:` section (the checker requires it when the class body
declares attributes, e.g. dataclass fields).

**Type annotations** on every parameter and return value (`-> None` included). Use built-in generics (`list[int]`,
`dict[str, Any]`) and `Optional[...]`.

**Imports:** one per line; grouped as standard library, third party, local project modules; each group sorted
alphabetically by module path, ignoring case; no wildcard imports; import modules rather than individual
classes/functions (typing names such as `Optional`/`Any` are the exception), e.g. `from torch import nn` and
`from torch.utils import data as torch_data`, then `nn.Module`.

**Formatting:** 4-space indentation, lines at most 80 characters, two blank lines between top-level definitions, one
between methods, double quotes for strings, f-strings for formatting.

**Naming:** `module_name`, `ClassName`, `function_name`, `method_name`, `CONSTANT_NAME`, `_private_name`, `variable_name`.
Descriptive names; no single-letter names except short loop indices and well-known tensor names (`x`, `y`, `q`, `k`, `v`).

**Comments:** explain *why*, not *what*. Block comments above the code they explain; inline comments two spaces after
code. TODOs are written `# TODO(name): what and why.` (the checker rejects any other form).

**README:** every project has a `README.md` created from the template with the ten required headings: Overview,
Layout, Quickstart, Configuration, Conventions, Testing, Logging, Outputs, Resuming, Troubleshooting. Fill every placeholder
(`<...>`); delete none of the headings.

## 4. Reproducibility rules

- A single `Config` holds every setting; it is logged to W&B and saved in each checkpoint. No hidden constants in
  other files that change behaviour between runs.
- Same seed on every rank (identical init); the sampler reshuffles per epoch deterministically from `seed + epoch`.
- No silent fallbacks: unsupported combinations raise with a message that names the flag to change
  (flash + fp32 on CUDA, FSDP + fp16, flash + mask).
- Test commands and their results are written into the README so a later reader can reproduce the verification.

## 5. What the checker enforces

| Rule | Check |
|---|---|
| Native models | forbidden module list; model files (`*model*`, `*attention*`, `*layers*`, `*blocks*`) may import only stdlib, `torch`, `numpy`, local modules; other files additionally `wandb`, `PIL`, `pandas`, `yaml`, `matplotlib`; any other import fails |
| No pretrained hubs | calls to `from_pretrained(...)` / `*.hub.load(...)` |
| One attention | `scaled_dot_product_attention` / `MultiheadAttention` outside `attention.py`; `Attention(...)` without `use_flash=` |
| Flag exists | `Config.use_flash_attention: bool` in `config.py` |
| Docstrings | module, class (with `Attributes:`), function (`Args:`/`Returns:`/`Raises:`/`Yields:`), summary line |
| Types | every parameter and return annotated |
| Layout | <= 80 columns, import grouping and ordering, no wildcard imports, TODO format |
| README | exists with the ten headings |

The checker is a safety net, not the whole standard: the rest of the Google guide still applies.
