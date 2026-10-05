"""Batch inference with a progress bar.

Usage:
    python predict.py --run_name tabular --csv data.csv --out preds.csv

Loads `<out_dir>/<run_name>/final_model.pt`, applies the saved train-set
standardisation, writes class probabilities and, when the CSV has a `label`
column, prints accuracy. Single process on purpose: inference needs no DDP.
"""

import argparse
import json
import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import config
import data as data_mod
import model as model_mod


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Runs inference over a CSV and writes predictions.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.

    Raises:
        FileNotFoundError: If the run has no `final_model.pt` yet.
    """
    parser = argparse.ArgumentParser(description="Batch inference")
    parser.add_argument("--run_name", default="tabular")
    parser.add_argument("--out_dir", default="runs")
    parser.add_argument("--csv", default="data.csv")
    parser.add_argument("--out", default="")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args(argv)

    run_dir = os.path.join(args.out_dir, args.run_name)
    weights = os.path.join(run_dir, "final_model.pt")
    if not os.path.exists(weights):
        raise FileNotFoundError(f"{weights} not found; train first.")
    cfg = config.Config(run_name=args.run_name, out_dir=args.out_dir)
    model = model_mod.build_model(cfg)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with open(os.path.join(run_dir, "norm_stats.json")) as handle:
        stats = json.load(handle)
    frame = data_mod.load_frame(args.csv) if (
        data_mod.LABEL in pd.read_csv(args.csv, nrows=1)) else pd.read_csv(
            args.csv)
    x = torch.tensor(frame[data_mod.FEATURES].to_numpy(dtype=np.float32))
    x = (x - torch.tensor(stats["mean"])) / torch.tensor(stats["std"])

    probs = []
    with torch.no_grad():
        for start in tqdm(range(0, len(x), args.batch_size),
                          desc="inference"):
            logits = model(x=x[start:start + args.batch_size],
                           y=torch.zeros(len(x[start:start + args.batch_size]),
                                         dtype=torch.long))["logits"]
            probs.append(logits.softmax(-1))
    probs = torch.cat(probs)
    pred = probs.argmax(-1)
    out = pd.DataFrame(probs.numpy(),
                       columns=[f"p{i}" for i in range(probs.shape[1])])
    out.insert(0, "pred", pred.numpy())
    path = args.out or os.path.join(run_dir, "predictions.csv")
    out.to_csv(path, index=False)
    print(f"wrote {len(out)} predictions to {path}")
    if data_mod.LABEL in frame:
        acc = (pred.numpy() == frame[data_mod.LABEL].to_numpy()).mean()
        print(f"accuracy on {args.csv}: {acc:.4f} (includes training rows "
              "if this is the training file)")


if __name__ == "__main__":
    main()
