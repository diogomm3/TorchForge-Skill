"""Draws learning curves from a finished (or running) run's `metrics.jsonl`.

Usage:
    python plot_metrics.py runs/<name>                 # loss/acc/lr + more
    python plot_metrics.py runs/<name> --keys train/loss val/loss

It needs nothing but the local file, so it works for offline and deleted W&B
runs too. One PNG is written to `runs/<name>/plots/`.
"""

import argparse
import os
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  pylint: disable=C0413

import metrics_log  # noqa: E402  pylint: disable=C0413

_DEFAULT_PREFIXES = ("train/loss", "val/loss", "val/acc", "train/lr",
                     "train/grad_norm", "perf/")


def main(argv: Optional[list[str]] = None) -> None:
    """Parses flags and writes the plot.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.

    Raises:
        SystemExit: If the run has no metrics file.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--keys", nargs="*", default=None,
                        help="Metric names to draw (default: common ones).")
    args = parser.parse_args(argv)
    path = os.path.join(args.run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found")
    series: dict[str, tuple[list[int], list[float]]] = {}
    for record in metrics_log.load_metrics(path):
        for key, value in record.items():
            if key in ("time", "step"):
                continue
            steps, values = series.setdefault(key, ([], []))
            steps.append(record["step"])
            values.append(value)
    keys = args.keys or [k for k in sorted(series)
                         if k.startswith(_DEFAULT_PREFIXES)][:12]
    if not keys:
        raise SystemExit("no matching metrics to plot")
    cols = min(3, len(keys))
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows),
                             squeeze=False)
    for axis, key in zip(axes.flat, keys):
        steps, values = series[key]
        axis.plot(steps, values, marker="." if len(steps) < 60 else None)
        axis.set_title(key, fontsize=9)
        axis.set_xlabel("step")
        axis.grid(alpha=0.3)
    for axis in list(axes.flat)[len(keys):]:
        axis.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.join(args.run_dir, "plots"), exist_ok=True)
    out = os.path.join(args.run_dir, "plots", "curves.png")
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
