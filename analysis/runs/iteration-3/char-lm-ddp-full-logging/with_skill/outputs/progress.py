"""Rank-0 progress bars (tqdm) for training and inference.

Every bar is created through `make_bar`, so there is exactly one place that
decides who prints. Non-main ranks get a silent bar with the same interface,
which means loops never need `if info.is_main` around a bar. If `tqdm` is not
installed the bars degrade to silent ones instead of crashing a long job.
"""

import sys
from typing import Any, Iterable, Iterator, Optional

try:
    from tqdm import tqdm
except ImportError:  # Progress bars are a convenience, never a requirement.
    tqdm = None


class NullBar:
    """A silent stand-in with the subset of the tqdm interface we use.

    Attributes:
        n: Number of completed units.
        total: Number of expected units, or None.
    """

    def __init__(self, total: Optional[int] = None, initial: int = 0) -> None:
        """Creates the silent bar.

        Args:
            total: Number of expected units.
            initial: Units already completed.
        """
        self.n = initial
        self.total = total

    def update(self, n: int = 1) -> None:
        """Advances the counter.

        Args:
            n: Units to add.
        """
        self.n += n

    def reset(self, total: Optional[int] = None) -> None:
        """Restarts the counter.

        Args:
            total: New expected number of units; unchanged if None.
        """
        self.n = 0
        if total is not None:
            self.total = total

    def set_postfix(self, **kwargs: Any) -> None:
        """Ignored; present for interface compatibility.

        Args:
            **kwargs: Ignored.
        """

    def close(self) -> None:
        """Ignored; present for interface compatibility."""


def make_bar(
    total: Optional[int],
    desc: str,
    enabled: bool,
    position: int = 0,
    leave: bool = True,
    initial: int = 0,
    unit: str = "it",
) -> Any:
    """Creates a progress bar that is silent unless `enabled`.

    Args:
        total: Number of expected units.
        desc: Short label shown at the left of the bar.
        enabled: True only on the main rank with progress turned on.
        position: Terminal row; nested bars use consecutive rows.
        leave: Whether the finished bar stays on screen.
        initial: Units already completed (used when resuming).
        unit: Unit label, e.g. `step` or `batch`.

    Returns:
        A tqdm bar, or a `NullBar` when disabled or tqdm is missing.
    """
    if not enabled or tqdm is None:
        return NullBar(total, initial)
    return tqdm(total=total, desc=desc, position=position, leave=leave,
                initial=initial, unit=unit, dynamic_ncols=True,
                mininterval=0.5, file=sys.stderr)


def iterate(
    items: Iterable[Any],
    total: Optional[int],
    desc: str,
    enabled: bool,
    position: int = 0,
    leave: bool = True,
    unit: str = "batch",
) -> Iterator[Any]:
    """Yields the items of `items` while advancing a progress bar.

    Args:
        items: Any iterable, typically a DataLoader.
        total: Number of items to expect.
        desc: Bar label.
        enabled: Whether to print the bar.
        position: Terminal row of the bar.
        leave: Whether the finished bar stays on screen.
        unit: Unit label.

    Yields:
        The items, unchanged.
    """
    bar = make_bar(total, desc, enabled, position, leave, unit=unit)
    try:
        for item in items:
            yield item
            bar.update(1)
    finally:
        bar.close()


def write(message: str) -> None:
    """Prints a line without corrupting active bars.

    Args:
        message: Text to print.
    """
    if tqdm is not None:
        tqdm.write(message, file=sys.stderr)
    else:
        print(message, file=sys.stderr)
