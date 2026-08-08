"""Distributed (or single-process) inference over a dataset split.

Loads the consolidated `final_model.pt` (or `--weights PATH`), runs the model
over `--infer_split` with a tqdm bar on rank 0, and writes to
`<out_dir>/<run_name>/inference/`:

* `metrics.json`: split, number of examples, aggregated metrics, weights path.
* `predictions.jsonl`: one JSON object per example, only if `data.py` defines
  the optional `predictions(batch, outputs)` hook.

Launch exactly like training; it also works with a single process:

    python infer.py --run_name myrun
    torchrun --standalone --nproc_per_node=4 infer.py --run_name myrun

Each rank holds a full model replica (inference needs no gradient sync), so
models that only fit sharded must be exported to a larger device first.
"""

import json
import os
import sys
from typing import Any, Optional

import torch
import torch.distributed as dist

import config
import data as data_mod
import dist_utils
import model as model_mod
import train


def main(argv: Optional[list[str]] = None) -> None:
    """Runs inference and writes the result files.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.

    Raises:
        FileNotFoundError: If the weights file does not exist.
    """
    cfg = config.parse_config(argv)
    info = dist_utils.setup_distributed()
    try:
        dist_utils.seed_everything(cfg.seed)
        run_dir = os.path.join(cfg.out_dir, cfg.run_name)
        weights = cfg.weights or os.path.join(run_dir, "final_model.pt")
        if not os.path.exists(weights):
            raise FileNotFoundError(f"weights not found: {weights}")
        train_ds, val_ds = data_mod.build_datasets(cfg)
        dataset = val_ds if cfg.infer_split == "val" else train_ds
        loader, _ = train.make_loader(dataset, cfg, info, train=False)
        model = model_mod.build_model(cfg).to(info.device)
        model.load_state_dict(torch.load(weights, map_location=info.device))
        model.eval()
        amp = dist_utils.amp_dtype(cfg.precision)

        def autocast() -> Any:
            if amp is None:
                return torch.autocast(info.device.type, enabled=False)
            return torch.autocast(info.device.type, dtype=amp)

        rows: list[Any] = []
        hook = getattr(data_mod, "predictions", None)

        def collect(batch: dict[str, Any], outputs: dict[str, Any]) -> None:
            if hook is not None:
                rows.extend(hook(batch, outputs))

        metrics, _ = train.evaluate(
            model, loader, cfg, info, autocast,
            desc=f"infer[{cfg.infer_split}]", position=0, leave=True,
            collect=collect)
        gathered: list[Any] = [rows]
        if info.distributed:
            gathered = [None] * info.world_size
            dist.all_gather_object(gathered, rows)
        if info.is_main:
            out_dir = os.path.join(run_dir, "inference")
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "metrics.json"), "w",
                      encoding="utf-8") as handle:
                json.dump({"split": cfg.infer_split, "weights": weights,
                           "num_examples": len(dataset),
                           "world_size": info.world_size,
                           "metrics": metrics}, handle, indent=2)
            if hook is not None:
                with open(os.path.join(out_dir, "predictions.jsonl"), "w",
                          encoding="utf-8") as handle:
                    for part in gathered:
                        for row in part:
                            handle.write(json.dumps(row) + "\n")
            print(json.dumps(metrics))
    finally:
        dist_utils.cleanup()


if __name__ == "__main__":
    main(sys.argv[1:])
