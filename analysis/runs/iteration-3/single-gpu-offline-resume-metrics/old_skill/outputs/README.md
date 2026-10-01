# Tabular 3-class classifier

Residual MLP that classifies 8 numeric features (f1..f8) from `data.csv` (2000 rows) into classes 0/1/2.

## Overview

* **Model:** residual MLP, hidden 64, 2 blocks, ~18k parameters
* **Data:** `data.csv`, 80/20 seeded split, standardised with train statistics (`norm_stats.json`)
* **Strategy:** DDP, precision fp32
* **Attention:** `use_flash_attention=false` (no attention layers) (see Conventions)
* **Logging:** Weights & Biases, level `full`,
  project `tabular-classifier`, offline mode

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
| `smoke_test.py` | Pre-flight forward/backward/overfit/distributed checks. |
| `check_conventions.py` | Gate for the project conventions. |
| `launch.sh` | `torchrun` launcher (single and multi node). |

## Quickstart

```bash
pip install -r requirements.txt
python smoke_test.py && python smoke_test.py --dist-check   # must pass first
python check_conventions.py                                  # must pass
NPROC=1 ./launch.sh --run_name tabular --max_steps 1000   # train
```

Multi-node: run `NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<ip> ./launch.sh` on
each node.

## Configuration

Every field of `Config` in `config.py` is a flag (`--lr 1e-3`,
`--use_flash_attention false`). Architecture and dataset parameters go in
`--model_args '<json>'` and `--data_args '<json>'`. The effective global batch
is `batch_size * grad_accum * world_size`.

Defaults are set in `config.py` for this small task (lr 2e-3, 1000 steps, eval every 50). Every metric is also appended to `runs/<run>/metrics.jsonl` (`python export_metrics.py --run_name <run>` makes `metrics.csv`). `python predict.py --run_name <run>` runs inference with a tqdm bar. tqdm is an approved exception to the import allowlist: the user asked for progress bars.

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

## Resuming

Re-run the same command: `--resume auto` (default) continues from the latest
complete checkpoint in `runs/<run_name>/checkpoints/` with the same W&B run.
Checkpoints use `torch.distributed.checkpoint`, so they load under a different
world size or strategy. `runs/<run_name>/final_model.pt` holds consolidated
weights.

## Troubleshooting

| Symptom | Likely cause and fix |
|---------|----------------------|
| Hang at an FSDP forward | A rank skipped a collective (e.g. rank-0-only forward). |
| `params got NO gradient` | Unused parameters: remove them or set `--find_unused_parameters true`. |
| Flash attention error | fp32 on CUDA, unsupported head dim, or a mask: use bf16, change the model, or `--use_flash_attention false`. |
| Overfit check fails | Wrong labels, loss, masking or lr: fix the code, do not just raise `--steps`. |
| `data_wait_frac` high | Dataloader-bound: raise `--num_workers`. |
