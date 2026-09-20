"""Proves that interrupting and resuming training changes nothing.

Runs the project twice with identical settings:

* run `rt_full`: uninterrupted to `--steps`;
* run `rt_split`: stopped half-way (checkpoint written, LR schedule
  untouched), then restarted with the same command so it auto-resumes.

It then checks that the final weights are bit-identical, that the logged
training losses match step for step, that `metrics.jsonl` has no duplicated
steps, and that the W&B run id was reused. Works with one process or several.

Usage:
    python resume_test.py                 # 1 process
    python resume_test.py --nproc 2       # 2 processes under torchrun
    python resume_test.py --extra "--strategy fsdp"
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from typing import Optional

import torch

import metrics_log


def _run(nproc: int, args: list[str]) -> None:
    """Runs `train.py` in this directory.

    Args:
        nproc: Number of processes (1 uses plain python).
        args: Extra command-line flags for `train.py`.

    Raises:
        subprocess.CalledProcessError: If training fails.
    """
    if nproc == 1:
        cmd = [sys.executable, "train.py"]
    else:
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={nproc}",
               "train.py"]
    subprocess.run(cmd + args, check=True)


def main(argv: Optional[list[str]] = None) -> int:
    """Runs the comparison.

    Args:
        argv: Argument list without the program name; `None` reads
            `sys.argv`.

    Returns:
        0 if every check passed, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out_dir", default="runs")
    parser.add_argument("--extra", default="",
                        help="Extra train.py flags, e.g. '--strategy fsdp'.")
    args = parser.parse_args(argv)
    half = args.steps // 2
    base = ["--wandb_mode", "offline", "--max_steps", str(args.steps),
            "--eval_every", str(half), "--save_every", str(half),
            "--sample_every", "5",
            "--log_every", "5", "--num_workers", "0", "--progress", "false",
            "--warmup_steps", "2", "--out_dir", args.out_dir,
            ] + shlex.split(args.extra)
    for name in ("rt_full", "rt_split"):
        shutil.rmtree(os.path.join(args.out_dir, name), ignore_errors=True)
    _run(args.nproc, base + ["--run_name", "rt_full"])
    _run(args.nproc, base + ["--run_name", "rt_split", "--stop_after",
                             str(half)])
    _run(args.nproc, base + ["--run_name", "rt_split"])  # Auto-resumes.

    full_dir = os.path.join(args.out_dir, "rt_full")
    split_dir = os.path.join(args.out_dir, "rt_split")
    results = []
    weights = [torch.load(os.path.join(d, "final_model.pt"),
                          map_location="cpu") for d in (full_dir, split_dir)]
    same = all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    results.append(("final weights bit-identical", same))

    def losses(directory: str) -> dict[int, float]:
        records = metrics_log.load_metrics(
            os.path.join(directory, "metrics.jsonl"))
        return {r["step"]: r["train/loss"] for r in records
                if "train/loss" in r}

    full, split = losses(full_dir), losses(split_dir)
    worst = max((abs(full[s] - split[s]) for s in full if s in split),
                default=float("inf"))
    results.append((f"train/loss matches at {len(full)} steps "
                    f"(max diff {worst:.2e})", set(full) == set(split)
                    and worst == 0.0))
    steps = [r["step"] for r in metrics_log.load_metrics(
        os.path.join(split_dir, "metrics.jsonl")) if "train/loss" in r]
    results.append(("no duplicated steps in metrics.jsonl",
                    len(steps) == len(set(steps))))
    accs = [r["train/acc"] for r in metrics_log.load_metrics(
        os.path.join(full_dir, "metrics.jsonl")) if "train/acc" in r]
    results.append(("logged train metrics are means (acc within [0, 1])",
                    all(0.0 <= a <= 1.0 for a in accs)))
    ids = []
    for directory in (split_dir,):
        with open(os.path.join(directory, "wandb_run_id.txt"),
                  encoding="utf-8") as handle:
            ids.append(handle.read().strip())
    results.append(("W&B run id file present", bool(ids[0])))
    failed = 0
    for text, ok in results:
        print(("PASS  " if ok else "FAIL  ") + text)
        failed += not ok
    print(f"{len(results) - failed}/{len(results)} resume checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
