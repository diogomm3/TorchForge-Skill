# Tabular classifier (data.csv)

A small residual MLP that classifies the 2000 rows of `data.csv` (features f1..f8, label 0/1/2).

## Overview

* **Model:** residual MLP, 2 blocks, width 64, 34,307 parameters, dropout 0.1
* **Data:** `data.csv`, 2000 rows, fixed-seed 80/20 train/val split, standardised with train statistics
* **Strategy:** DDP, precision bf16
* **Attention:** no attention layers in this model; the flag is inert
* **Logging:** Weights & Biases, level `full`,
  project `tabular-classifier`, offline by default

## Layout

| File | Purpose |
|------|---------|
| `config.py` | Every setting as a dataclass and CLI flag. |
| `model.py` | Native PyTorch model (`build_model`). |
| `attention.py` | The single attention implementation (flash flag). |
| `data.py` | Datasets and W&B sample hooks. |
| `dist_utils.py` | Process group, seeding, DDP/FSDP2 wrapping. |
| `wandb_logging.py` | W&B logger with three logging levels. |
| `train.py` | Training loop, evaluation, checkpointing, resume. |
| `infer.py` | Distributed or single-process inference with progress bar. |
| `progress.py` | Rank-0 tqdm bars (epochs, steps, evaluation, inference). |
| `metrics_log.py` | Local `metrics.jsonl` / `metrics.csv` writer. |
| `plot_metrics.py` | Draws learning curves from `metrics.jsonl`. |
| `smoke_test.py` | Pre-flight forward/backward/overfit/distributed checks. |
| `check_conventions.py` | Gate for the project conventions. |
| `launch.sh` | `torchrun` launcher (single and multi node). |

## Quickstart

```bash
pip install -r requirements.txt
python smoke_test.py && python smoke_test.py --dist-check   # must pass first
python check_conventions.py                                  # must pass
NPROC=1 ./launch.sh --run_name r1 --max_steps 300   # train
```

Multi-node: run `NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<ip> ./launch.sh` on
each node.

## Configuration

Every field of `Config` in `config.py` is a flag (`--lr 1e-3`,
`--use_flash_attention false`). Architecture and dataset parameters go in
`--model_args '<json>'` and `--data_args '<json>'`. The effective global batch
is `batch_size * grad_accum * world_size`.

Defaults changed: lr 3e-3, max_steps 300, warmup 20, eval/save/hist every 50, num_workers 0, wandb_mode offline (online also falls back to offline).

## Conventions

* **Native code only.** Models are written with `torch` primitives and this
  project's modules. No model code is imported from torchvision, timm, monai,
  transformers or similar. Reading their source for reference is fine.
* **One attention implementation.** All attention goes through
  `attention.Attention`. `use_flash_attention=true` forces the PyTorch flash
  backend (and fails loudly if it is unsupported, for example fp32 on CUDA or
  an arbitrary mask); `false` uses the explicit reference implementation. Both
  produce the same results (smoke-test check 6).
* **Google Python style.** Docstrings with `Args:`/`Returns:`/`Raises:`, type
  annotations, 80-column lines, sorted imports. Enforced by
  `python check_conventions.py`.

## Testing

`python smoke_test.py` runs: model build, data batch, forward, backward (all
parameters get finite gradients), overfit one batch, attention flash vs
reference, W&B sample hooks, mixed precision. `--dist-check` adds a two-process gloo/CPU check
of the configured strategy. Record the results here:

See RESULT.md for the real printed output.

## Logging

W&B level `full` records: scalars, learning rate, gradient norm and clip rate,
throughput and step/data time, memory, per-layer weight/gradient norms and
update ratios, weight/gradient/activation histograms, model graph, data
samples and predictions, per-rank straggler statistics, checkpoint artifacts
and code. Use `--wandb_mode offline` and `wandb sync <dir>` on machines
without internet.

## Outputs

Everything a run produces lives in `runs/<run_name>/`:

| File | Content |
|------|---------|
| `metrics.jsonl` | Every logged scalar, one JSON line per log call: `time`, `step`, `train/...`, `val/...`. Written even if W&B is offline or disabled. |
| `metrics.csv` | The same data, one row per step (written when the run ends). |
| `summary.json` | Best and final metrics. |
| `run_info.json` | Configuration, environment, W&B mode requested and used. |
| `checkpoints/`, `final_model.pt` | Resume checkpoints and consolidated weights. |
| `inference/` | Output of `infer.py`: `metrics.json`, `predictions.jsonl`. |
| `wandb/`, `sync_wandb.sh` | W&B files; the script uploads an offline run later. |

Draw graphs at any time: `python plot_metrics.py runs/<run_name>`.

Progress bars (tqdm, rank 0 only, `--progress false` to hide): an epoch bar, a
step bar inside the epoch (one step = one optimizer update of
`batch_size * grad_accum * world_size` examples), and an evaluation bar. Inference
shows its own batch bar.

## Resuming

Re-run the same command: `--resume auto` (default) continues from the latest
complete checkpoint in `runs/<run_name>/checkpoints/`, with the same W&B run id.
A checkpoint holds model, optimizer, scheduler, GradScaler, step counters, the
position inside the epoch and the random state of every rank, so a resumed run
reproduces an uninterrupted one (same world size). Checkpoints use
`torch.distributed.checkpoint`, so they also load under a different world size
or strategy (the random state is then not restored). SIGTERM (preemption)
saves a checkpoint before exiting. On resume, `metrics.jsonl` is cut back to
the restored step so no step appears twice. `--resume none` starts fresh and
clears `metrics.jsonl`. `resume_test.py` proves this for your project.

## Offline W&B

`--wandb_mode online` (default) falls back to `offline` automatically when
credentials or network are missing; a notice is printed and
`runs/<run_name>/sync_wandb.sh` is written. Upload later with
`bash runs/<run_name>/sync_wandb.sh` (needs `WANDB_API_KEY`). A connection lost
mid-run is buffered by W&B in the run directory and synced the same way.

## Single process

All scripts work with one process (`python train.py`, rank 0, CPU or one GPU)
and with `torchrun --nproc_per_node=N`; no flag changes are needed.

## Troubleshooting

| Symptom | Likely cause and fix |
|---------|----------------------|
| Hang at an FSDP forward | A rank skipped a collective (e.g. rank-0-only forward). |
| `params got NO gradient` | Unused parameters: remove them or set `--find_unused_parameters true`. |
| Flash attention error | fp32 on CUDA, unsupported head dim, or a mask: use bf16, change the model, or `--use_flash_attention false`. |
| Overfit check fails | Wrong labels, loss, masking or lr: fix the code, do not just raise `--steps`. |
| `data_wait_frac` high | Dataloader-bound: raise `--num_workers`. |
