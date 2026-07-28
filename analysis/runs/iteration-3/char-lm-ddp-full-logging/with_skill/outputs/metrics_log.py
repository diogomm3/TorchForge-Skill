"""Machine-readable run records: `metrics.jsonl`, `metrics.csv`, summaries.

W&B can be offline, down or deleted later, so every scalar that is logged is
ALSO appended to a local file. One JSON object per line:
`{"time": <unix seconds>, "step": <optimizer step>, "train/loss": 2.3, ...}`.
`plot_metrics.py` and any notebook can draw graphs from this file alone.

Only rank 0 writes. A resumed run first drops records beyond the restored
step, so the file never holds duplicate or "future" steps.
"""

import csv
import json
import math
import os
import time
from typing import Any, Optional


def _scalar(value: Any) -> Optional[float]:
    """Converts a loggable value to a float, or None if it is not a scalar.

    Args:
        value: A python number, numpy scalar or one-element tensor.

    Returns:
        The value as a float (None for non-finite numbers and for media such
        as histograms, images and tables).
    """
    if isinstance(value, bool):
        return float(value)
    try:
        if hasattr(value, "numel") and value.numel() != 1:
            return None
        number = float(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    return number if math.isfinite(number) else None


class MetricsWriter:
    """Appends scalar metrics to a JSON-lines file (rank 0 only).

    Attributes:
        path: The `metrics.jsonl` path.
        enabled: Whether this process writes.
    """

    def __init__(self, path: str, enabled: bool) -> None:
        """Creates the writer.

        Args:
            path: Destination `metrics.jsonl`.
            enabled: True on the main rank when the file is wanted.
        """
        self.path = path
        self.enabled = enabled
        self._handle = None
        if enabled:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def truncate_after(self, step: int) -> None:
        """Drops records whose step is greater than `step`.

        Called once at start-up: with the restored step when resuming, or
        with -1 for a fresh run (clears a stale file).

        Args:
            step: Last step to keep; -1 removes everything.
        """
        if not self.enabled or not os.path.exists(self.path):
            return
        kept = []
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A line cut by a crash is simply dropped.
                if record.get("step", 0) <= step:
                    kept.append(line if line.endswith("\n") else line + "\n")
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.writelines(kept)

    def write(self, step: int, values: dict[str, Any]) -> None:
        """Appends one record holding the scalar entries of `values`.

        Args:
            step: Optimizer step (the x-axis).
            values: Metric names to values; non-scalars are skipped.
        """
        if not self.enabled:
            return
        scalars = {k: v for k, v in
                   ((k, _scalar(v)) for k, v in values.items())
                   if v is not None and k != "step"}
        if not scalars:
            return
        if self._handle is None:
            self._handle = open(self.path, "a", encoding="utf-8")
        record = {"time": round(time.time(), 3), "step": int(step), **scalars}
        self._handle.write(json.dumps(record) + "\n")
        self._handle.flush()  # A crash must not lose the history.

    def close(self) -> None:
        """Closes the file."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def load_metrics(path: str) -> list[dict[str, Any]]:
    """Reads a `metrics.jsonl` file.

    Args:
        path: File written by `MetricsWriter`.

    Returns:
        The records in file order (malformed lines are skipped).
    """
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def export_csv(jsonl_path: str, csv_path: str) -> int:
    """Converts `metrics.jsonl` to a wide CSV (one row per step).

    Args:
        jsonl_path: Source file.
        csv_path: Destination file.

    Returns:
        The number of rows written.
    """
    rows: dict[int, dict[str, Any]] = {}
    for record in load_metrics(jsonl_path):
        rows.setdefault(record["step"], {}).update(record)
    columns = ["step"] + sorted({k for r in rows.values() for k in r
                                 if k not in ("step", "time")})
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns,
                                extrasaction="ignore")
        writer.writeheader()
        for step in sorted(rows):
            writer.writerow(rows[step])
    return len(rows)
