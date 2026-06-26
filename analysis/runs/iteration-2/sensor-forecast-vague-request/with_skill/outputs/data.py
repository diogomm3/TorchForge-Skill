"""Sensor forecasting data: sliding windows over sensors.csv.

DATA CONTRACT (see the template for the full text)
    `build_datasets(cfg) -> (train_ds, val_ds)`; items are dicts with keys
    `x` (context, shape (context, sensors)) and `y` (the following `horizon`
    steps, shape (horizon, sensors)), matching `model.forward`.

Design choices (why):
    * The split is by TIME (first 70% train, next 15% validation, the rest is
      held out as a test region that training never touches) so no future
      value leaks into training.
    * Each sensor is standardised with mean/std from the TRAIN period only.
    * Validation windows may use the end of the train period as context (that
      is the past, so it is legitimate) but their targets lie fully inside the
      validation region.
    * `{"synthetic": true}` in `--data_args` replaces the CSV with a sum of
      noisy sinusoids, for tests on machines without the file.

CSV format: a `timestamp` column (ignored, rows are assumed equally spaced and
ordered) and one column per sensor.
"""

import os
from typing import Any, Optional

import numpy as np
import torch
from torch.utils import data as torch_data

NUM_SENSORS = 6
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15


def _synthetic_series(length: int = 1500) -> np.ndarray:
    """Creates a noisy multi-sensor sinusoid series for tests.

    Args:
        length: Number of timesteps.

    Returns:
        Float32 array of shape (length, NUM_SENSORS).
    """
    rng = np.random.default_rng(0)
    t = np.arange(length)[:, None]
    periods = 50.0 + 10.0 * np.arange(NUM_SENSORS)[None, :]
    series = np.sin(2 * np.pi * t / periods) * (1 + np.arange(NUM_SENSORS))
    series = series + 0.1 * rng.standard_normal(series.shape)
    return series.astype(np.float32)


def load_series(path: str, synthetic: bool = False) -> np.ndarray:
    """Reads the sensor table.

    Args:
        path: CSV file with a `timestamp` column and one column per sensor.
        synthetic: Generate a synthetic series instead of reading `path`.

    Returns:
        Float32 array of shape (timesteps, sensors).

    Raises:
        FileNotFoundError: If `path` does not exist and `synthetic` is False.
        ValueError: If the file has NaNs or the wrong number of sensors.
    """
    if synthetic:
        return _synthetic_series()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found; pass --data_args "
            "'{\"csv_path\": \"/path/to/sensors.csv\"}' or "
            "'{\"synthetic\": true}'.")
    import pandas as pd  # pylint: disable=import-outside-toplevel

    frame = pd.read_csv(path)
    values = frame.drop(columns=["timestamp"], errors="ignore")
    array = values.to_numpy(dtype=np.float32)
    if array.shape[1] != NUM_SENSORS:
        raise ValueError(
            f"expected {NUM_SENSORS} sensor columns, got {array.shape[1]}.")
    if not np.isfinite(array).all():
        raise ValueError("sensor table contains NaN or inf values.")
    return array


class WindowDataset(torch_data.Dataset):
    """Stride-1 (context, horizon) windows over a standardised series.

    Attributes:
        series: Standardised series, shape (timesteps, sensors).
        context: Number of past steps given to the model.
        horizon: Number of future steps to predict.
        starts: Index of the first target step of every window.
    """

    def __init__(
        self, series: np.ndarray, context: int, horizon: int,
        first_target: int, last_target: int,
    ) -> None:
        """Defines the windows.

        Args:
            series: Standardised series, shape (timesteps, sensors).
            context: Past steps per window.
            horizon: Future steps per window.
            first_target: Earliest index a window's targets may start at.
            last_target: Exclusive end of the region the targets live in.
        """
        self.series = torch.from_numpy(series)
        self.context = context
        self.horizon = horizon
        lowest = max(first_target, context)
        self.starts = np.arange(lowest, last_target - horizon + 1)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.starts[index])
        return {
            "x": self.series[start - self.context:start],
            "y": self.series[start:start + self.horizon],
            "start": torch.tensor(start),
        }


def build_datasets(cfg: Any) -> tuple[torch_data.Dataset, torch_data.Dataset]:
    """Builds the training and validation datasets.

    Args:
        cfg: The project `Config`; `data_args` accepts `csv_path`, `context`,
            `horizon` and `synthetic`.

    Returns:
        A `(train_ds, val_ds)` tuple.

    Raises:
        ValueError: If the series is too short for the requested windows.
    """
    kwargs = {"csv_path": "sensors.csv", "context": 96, "horizon": 24,
              "synthetic": False}
    kwargs.update(cfg.data_kwargs())
    series = load_series(kwargs["csv_path"], kwargs["synthetic"])
    context, horizon = kwargs["context"], kwargs["horizon"]
    total = len(series)
    train_end = int(total * TRAIN_FRACTION)
    val_end = int(total * (TRAIN_FRACTION + VAL_FRACTION))
    if train_end < context + horizon or val_end - train_end < horizon:
        raise ValueError("series too short for context + horizon.")
    mean = series[:train_end].mean(axis=0)
    std = series[:train_end].std(axis=0) + 1e-6
    standardised = (series - mean) / std
    train_ds = WindowDataset(standardised, context, horizon, 0, train_end)
    val_ds = WindowDataset(
        standardised, context, horizon, train_end, val_end)
    for ds in (train_ds, val_ds):
        ds.mean, ds.std = mean, std
    return train_ds, val_ds


def _forecast_figure(
    x: torch.Tensor, y: torch.Tensor, pred: Optional[torch.Tensor]
) -> Any:
    """Plots context, truth and forecast for every sensor of one window.

    Args:
        x: Context, shape (context, sensors).
        y: True future, shape (horizon, sensors).
        pred: Forecast of the same shape as `y`, or None.

    Returns:
        A matplotlib figure; the caller must close it.
    """
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    # pylint: disable-next=import-outside-toplevel
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(NUM_SENSORS, 1, figsize=(6, 7), sharex=True)
    context, horizon = x.shape[0], y.shape[0]
    past, future = np.arange(context), np.arange(context, context + horizon)
    for k, ax in enumerate(axes):
        ax.plot(past, x[:, k], color="gray", lw=1)
        ax.plot(future, y[:, k], color="tab:blue", lw=1.5, label="truth")
        if pred is not None:
            ax.plot(future, pred[:, k], color="tab:red", lw=1.5,
                    ls="--", label="forecast")
        ax.set_ylabel(f"s{k}", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    return fig


def log_samples(
    batch: dict[str, torch.Tensor],
    outputs: Optional[dict[str, torch.Tensor]],
    n: int = 16,
) -> dict[str, Any]:
    """Builds W&B tables of forecast plots and per-sensor errors.

    At step 0 (`outputs` is None) only the context and true future are drawn,
    which exposes misaligned windows or bad scaling immediately.

    Args:
        batch: CPU batch dict with `x`, `y` and `start`.
        outputs: CPU model outputs with `pred`, or None.
        n: Maximum number of rows; images are capped at 6 to stay cheap.

    Returns:
        A dict with a `wandb.Table` under the key `forecast_samples`.
    """
    import wandb  # pylint: disable=import-outside-toplevel
    # pylint: disable-next=import-outside-toplevel
    from matplotlib import pyplot as plt

    columns = ["idx", "target_start", "plot", "mae"]
    columns += [f"mae_s{k}" for k in range(NUM_SENSORS)]
    table = wandb.Table(columns=columns)
    for i in range(min(n, len(batch["y"]), 64)):
        pred = outputs["pred"][i] if outputs is not None else None
        image, mae, per_sensor = None, -1.0, [-1.0] * NUM_SENSORS
        if pred is not None:
            error = (pred - batch["y"][i]).abs()
            mae = float(error.mean())
            per_sensor = [round(float(v), 4) for v in error.mean(0)]
        if i < 6:
            fig = _forecast_figure(batch["x"][i], batch["y"][i], pred)
            image = wandb.Image(fig)
            plt.close(fig)
        table.add_data(i, int(batch["start"][i]), image, mae, *per_sensor)
    return {"forecast_samples": table}


def dataset_summary(
    train_ds: WindowDataset, val_ds: WindowDataset
) -> dict[str, Any]:
    """Summarises the datasets for the W&B run summary.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.

    Returns:
        Dict with window counts, window shape and train-period statistics.
    """
    return {
        "train_windows": len(train_ds), "val_windows": len(val_ds),
        "context": train_ds.context, "horizon": train_ds.horizon,
        "num_sensors": NUM_SENSORS, "series_length": len(train_ds.series),
        "train_mean": [round(float(v), 4) for v in train_ds.mean],
        "train_std": [round(float(v), 4) for v in train_ds.std],
    }
