"""Mechanical gate for the project conventions.

Run from the project directory:

    python check_conventions.py            # exit code 1 if anything is wrong

It enforces, on every `*.py` file next to it:

1. Native models only. Model code (any file whose name contains "model",
   "attention", "layers" or "blocks") may import only the standard library,
   `torch`, `numpy` and sibling project modules. Imports of model libraries
   (torchvision, timm, monai, transformers, flash_attn, ...) are rejected in
   every file, as are `from_pretrained(` and `torch.hub` calls. Reading
   those libraries' source for reference is fine; importing them is not.
2. One attention implementation. `scaled_dot_product_attention` and
   `nn.MultiheadAttention` may appear only in `attention.py`, and every
   `Attention(...)` construction must pass `use_flash=` explicitly.
3. Google Python Style Guide basics: module/class/function docstrings with
   `Args:`, `Returns:`, `Raises:` and `Yields:` sections where applicable,
   a one-line summary ending in a period, type annotations on every
   parameter and return value, lines of at most 80 characters, grouped and
   alphabetically sorted imports, no wildcard imports, `TODO(name): ...`
   format for TODO comments.
4. `README.md` exists and has the required headings.

See references/conventions.md in the skill for the rationale.
"""

import ast
import io
import pathlib
import re
import sys
import tokenize
from typing import Iterator

MAX_LINE_LENGTH = 80

# Imports rejected everywhere: they provide ready-made models or kernels.
FORBIDDEN_MODULES = frozenset({
    "accelerate", "deepspeed", "diffusers", "einops", "flash_attn", "fairscale",
    "lightning", "monai", "pytorch_lightning", "segmentation_models_pytorch",
    "timm", "torchaudio", "torchtext", "torchvision", "transformers",
    "xformers",
})

# Third-party modules allowed in NON-model files (data I/O and logging only).
DATA_MODULES = frozenset({
    "matplotlib", "numpy", "pandas", "PIL", "torch", "wandb", "yaml",
    # tqdm: approved exception, the user explicitly asked for progress bars.
    "tqdm",
})

# Third-party modules allowed in model files.
MODEL_MODULES = frozenset({"numpy", "torch"})

MODEL_FILE_PATTERN = re.compile(r"(model|attention|layers|blocks)")
REQUIRED_README_HEADINGS = (
    "Overview", "Layout", "Quickstart", "Configuration", "Conventions",
    "Testing", "Logging", "Resuming", "Troubleshooting",
)
SECTION_RE = {
    "Args": re.compile(r"^\s*Args:\s*$", re.M),
    "Returns": re.compile(r"^\s*Returns:\s*$", re.M),
    "Raises": re.compile(r"^\s*Raises:\s*$", re.M),
    "Yields": re.compile(r"^\s*Yields:\s*$", re.M),
    "Attributes": re.compile(r"^\s*Attributes:\s*$", re.M),
}


def _is_model_file(path: pathlib.Path) -> bool:
    """Returns whether `path` is model code (strict import rule applies).

    Args:
        path: Path of a Python file.

    Returns:
        True if the file name looks like model code.
    """
    return MODEL_FILE_PATTERN.search(path.stem) is not None


def _stdlib() -> frozenset:
    """Returns the names of the standard-library modules.

    Returns:
        A frozenset of top-level standard-library module names.
    """
    return frozenset(sys.stdlib_module_names) | {"__future__"}


def _check_line_length(path: pathlib.Path, lines: list[str]) -> Iterator[str]:
    """Yields a violation for each line over the maximum length.

    Args:
        path: File being checked (used for messages).
        lines: The file's lines.

    Yields:
        One message per offending line.
    """
    for number, line in enumerate(lines, 1):
        if len(line.rstrip("\n")) > MAX_LINE_LENGTH:
            yield (f"{path}:{number}: line is {len(line.rstrip())} chars "
                   f"(max {MAX_LINE_LENGTH})")


def _check_todos(path: pathlib.Path, source: str) -> Iterator[str]:
    """Yields a violation for TODO comments not in `TODO(name): text` form.

    Only real comments are inspected (via the tokenizer), so the word in a
    string or docstring is ignored.

    Args:
        path: File being checked.
        source: The file's text.

    Yields:
        One message per malformed TODO.
    """
    readline = io.StringIO(source).readline
    for token in tokenize.generate_tokens(readline):
        if token.type == tokenize.COMMENT and "TODO" in token.string:
            if not re.search(r"#\s*TODO\([^)]+\):\s+\S", token.string):
                yield (f"{path}:{token.start[0]}: TODO must look like "
                       "`# TODO(name): text`")


def _top_module(name: str) -> str:
    """Returns the first component of a dotted module name.

    Args:
        name: A dotted module name such as `torch.nn.functional`.

    Returns:
        The first component, e.g. `torch`.
    """
    return name.split(".")[0]


def _check_imports(
    path: pathlib.Path, tree: ast.Module, local: frozenset
) -> Iterator[str]:
    """Checks import policy, grouping and ordering.

    Args:
        path: File being checked.
        tree: Parsed module.
        local: Names of sibling project modules.

    Yields:
        One message per violation.
    """
    std = _stdlib()
    allowed = MODEL_MODULES if _is_model_file(path) else DATA_MODULES
    previous_rank, previous_key = -1, ""
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                 else [node.module or ""])
        if isinstance(node, ast.ImportFrom) and any(
                a.name == "*" for a in node.names):
            yield f"{path}:{node.lineno}: wildcard import"
        top = _top_module(names[0])
        if top in FORBIDDEN_MODULES:
            yield (f"{path}:{node.lineno}: `{top}` is forbidden: write the "
                   "model/kernel natively with torch (reading its source for "
                   "reference is fine)")
            continue
        if top in std:
            rank = 0
        elif top in local:
            rank = 2
        elif top in allowed:
            rank = 1
        else:
            kind = "model" if _is_model_file(path) else "project"
            yield (f"{path}:{node.lineno}: `{top}` is not allowed in {kind} "
                   f"code (allowed: stdlib, local, {sorted(allowed)})")
            continue
        key = names[0].lower()
        if rank < previous_rank:
            yield (f"{path}:{node.lineno}: imports must be grouped "
                   "stdlib, third-party, local")
        elif rank == previous_rank and key < previous_key:
            yield (f"{path}:{node.lineno}: imports not sorted "
                   f"({names[0]} after {previous_key})")
        previous_rank, previous_key = rank, key


def _arg_names(func: ast.FunctionDef) -> list[str]:
    """Returns the documented parameter names of a function.

    Args:
        func: A function definition.

    Returns:
        Parameter names excluding `self` and `cls`.
    """
    args = func.args
    every = args.posonlyargs + args.args + args.kwonlyargs
    names = [a.arg for a in every if a.arg not in ("self", "cls")]
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _walk_no_nested(func: ast.FunctionDef) -> Iterator[ast.AST]:
    """Walks a function body without descending into nested functions.

    Args:
        func: A function definition.

    Yields:
        AST nodes belonging to `func` itself.
    """
    stack = list(func.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Lambda, ast.ClassDef)):
            continue  # Nested scopes are documented on their own.
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _check_function(
    path: pathlib.Path, func: ast.FunctionDef, owner: str
) -> Iterator[str]:
    """Checks one function's annotations and docstring.

    Args:
        path: File being checked.
        func: The function node.
        owner: Qualified-name prefix (class name or empty).

    Yields:
        One message per violation.
    """
    name = f"{owner}{func.name}"
    where = f"{path}:{func.lineno}: {name}"
    dunder = func.name.startswith("__") and func.name != "__init__"
    is_property = any(
        ast.unparse(d) in ("property", "functools.cached_property")
        for d in func.decorator_list)
    every = (func.args.posonlyargs + func.args.args + func.args.kwonlyargs)
    for arg in every:
        if arg.arg not in ("self", "cls") and arg.annotation is None:
            yield f"{where}: parameter `{arg.arg}` has no type annotation"
    if func.returns is None and func.name != "__init__":
        yield f"{where}: missing return annotation"
    if dunder:
        return
    doc = ast.get_docstring(func)
    if doc is None:
        yield f"{where}: missing docstring"
        return
    summary = doc.splitlines()[0]
    if not summary.endswith((".", "?", "!")) or len(summary) > MAX_LINE_LENGTH:
        yield f"{where}: first docstring line must be a sentence ending '.'"
    params = _arg_names(func)
    if params:
        if not SECTION_RE["Args"].search(doc):
            yield f"{where}: docstring lacks an `Args:` section"
        else:
            for param in params:
                if not re.search(rf"^\s*\*{{0,2}}{re.escape(param)}\b.*:",
                                 doc, re.M):
                    yield f"{where}: `{param}` not documented in Args"
    body = list(_walk_no_nested(func))
    has_value_return = any(
        isinstance(n, ast.Return) and n.value is not None for n in body)
    is_generator = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in body)
    if is_generator:
        if not SECTION_RE["Yields"].search(doc):
            yield f"{where}: generator docstring lacks `Yields:`"
    elif (has_value_return and not is_property
          and not SECTION_RE["Returns"].search(doc)):
        yield f"{where}: docstring lacks a `Returns:` section"
    if any(isinstance(n, ast.Raise) for n in body) and not SECTION_RE[
            "Raises"].search(doc):
        yield f"{where}: raises explicitly but lacks a `Raises:` section"


def _check_definitions(path: pathlib.Path, tree: ast.Module) -> Iterator[str]:
    """Checks module, class and function docstrings and annotations.

    Args:
        path: File being checked.
        tree: Parsed module.

    Yields:
        One message per violation.
    """
    if ast.get_docstring(tree) is None:
        yield f"{path}:1: missing module docstring"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield from _check_function(path, node, "")
        elif isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node)
            if doc is None:
                yield f"{path}:{node.lineno}: class {node.name} lacks docstring"
            elif (any(isinstance(n, ast.AnnAssign) for n in node.body)
                  or any(isinstance(n, ast.Assign) for n in node.body)):
                if not SECTION_RE["Attributes"].search(doc):
                    yield (f"{path}:{node.lineno}: class {node.name} has "
                           "attributes but no `Attributes:` section")
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    yield from _check_function(path, item, f"{node.name}.")


def _check_attention_policy(
    path: pathlib.Path, tree: ast.Module
) -> Iterator[str]:
    """Checks that attention goes through `attention.Attention` only.

    Args:
        path: File being checked.
        tree: Parsed module.

    Yields:
        One message per violation.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (func.attr if isinstance(func, ast.Attribute)
                else getattr(func, "id", ""))
        if path.name != "attention.py" and name in (
                "scaled_dot_product_attention", "MultiheadAttention"):
            yield (f"{path}:{node.lineno}: use attention.Attention, not "
                   f"`{name}` (single attention implementation policy)")
        if name == "Attention" and not any(
                k.arg == "use_flash" for k in node.keywords):
            yield (f"{path}:{node.lineno}: Attention(...) must pass "
                   "use_flash=<cfg.use_flash_attention> explicitly")
        if name in ("from_pretrained", "load") and isinstance(
                func, ast.Attribute):
            owner = ast.unparse(func.value)
            if name == "from_pretrained" or owner.endswith("hub"):
                yield (f"{path}:{node.lineno}: `{ast.unparse(func)}` pulls "
                       "external model code/weights")


def _check_config_flag(config_path: pathlib.Path) -> Iterator[str]:
    """Checks that `Config` defines `use_flash_attention: bool`.

    Args:
        config_path: Path of config.py.

    Yields:
        A message if the flag is missing.
    """
    if not config_path.exists():
        yield f"{config_path}: missing"
        return
    text = config_path.read_text()
    if not re.search(r"^\s+use_flash_attention:\s*bool", text, re.M):
        yield f"{config_path}: Config needs `use_flash_attention: bool`"


def _check_readme(directory: pathlib.Path) -> Iterator[str]:
    """Checks README.md exists and contains the required headings.

    Args:
        directory: Project directory.

    Yields:
        One message per missing heading (or a single one if no README).
    """
    readme = directory / "README.md"
    if not readme.exists():
        yield f"{readme}: missing"
        return
    headings = re.findall(r"^#+\s*(.+?)\s*$", readme.read_text(), re.M)
    for needed in REQUIRED_README_HEADINGS:
        if not any(h.lower().startswith(needed.lower()) for h in headings):
            yield f"{readme}: missing heading `{needed}`"


def check_directory(directory: pathlib.Path) -> list[str]:
    """Runs every check on the Python files of a project.

    Args:
        directory: Project directory (non-recursive).

    Returns:
        A list of human-readable violations; empty means everything passed.
    """
    files = sorted(p for p in directory.glob("*.py"))
    local = frozenset(p.stem for p in files)
    problems: list[str] = []
    for path in files:
        source = path.read_text()
        lines = source.splitlines()
        tree = ast.parse(source)
        problems += _check_line_length(path, lines)
        problems += _check_todos(path, source)
        problems += _check_imports(path, tree, local)
        problems += _check_definitions(path, tree)
        problems += _check_attention_policy(path, tree)
    problems += _check_config_flag(directory / "config.py")
    problems += _check_readme(directory)
    return problems


def main() -> None:
    """Prints violations and exits with status 1 if there are any."""
    directory = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    problems = check_directory(directory)
    for problem in problems:
        print(problem)
    print(f"\n{len(problems)} convention violation(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
