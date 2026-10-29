"""Converts the local `metrics.jsonl` of a run into a wide CSV for plotting.

Usage:
    python export_metrics.py --run_name tabular   # -> runs/tabular/metrics.csv

One row per (step); columns are metric names (`train/loss`, `val/acc`, ...).
Train and eval rows share a step, so they are merged by step.
"""

import argparse
import os
from typing import Optional, Sequence

import pandas as pd


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Writes `metrics.csv` next to `metrics.jsonl`.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.
    """
    parser = argparse.ArgumentParser(description="Export metrics to CSV")
    parser.add_argument("--run_name", default="tabular")
    parser.add_argument("--out_dir", default="runs")
    args = parser.parse_args(argv)
    run_dir = os.path.join(args.out_dir, args.run_name)
    frame = pd.read_json(os.path.join(run_dir, "metrics.jsonl"), lines=True)
    wide = frame.groupby("step").last().reset_index()
    path = os.path.join(run_dir, "metrics.csv")
    wide.to_csv(path, index=False)
    print(f"wrote {path}: {wide.shape[0]} rows, {wide.shape[1]} columns")


if __name__ == "__main__":
    main()
