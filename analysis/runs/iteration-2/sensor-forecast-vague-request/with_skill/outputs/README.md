# Sensor forecasting

Forecasts the next 24 timesteps of 6 sensors (`sensors.csv`, 4000 rows, one row per timestep) from the previous 96, trained with multi-GPU PyTorch and logged to Weights & Biases.

## Overview

* **Model:** patch transformer (PatchTST-style, native), 0.265M parameters, patch 8, dim 64, depth 3, 4 heads; forecast = last value + learned residual
* **Data:** `sensors.csv`; split by time 70/15/15 (the last 15% is never used by training or validation); per-sensor standardisation with train-period statistics; stride-1 windows
* **Strategy:** DDP, precision bf16
* **Attention:** `use_flash_attention=true` (see Conventions)
* **Logging:** Weights & Biases, level `full`,
  project `sensor-forecast`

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
NPROC=<gpus> ./launch.sh --run_name sensors-v1 --max_steps 3000   # train
```

Multi-node: run `NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<ip> ./launch.sh` on
each node.

## Configuration

Every field of `Config` in `config.py` is a flag (`--lr 1e-3`,
`--use_flash_attention false`). Architecture and dataset parameters go in
`--model_args '<json>'` and `--data_args '<json>'`. The effective global batch
is `batch_size * grad_accum * world_size`.

Defaults changed in `config.py`: lr 1e-3, weight_decay 0.01, warmup 200, max_steps 3000, sample_every 200, `wandb_project=sensor-forecast`. Data/model sizes: `--data_args '{"csv_path": "sensors.csv", "context": 96, "horizon": 24}'`. Metrics are in standardised units; `naive_mae` is the last-value baseline and `skill = 1 - mse/naive_mse`.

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
reference, mixed precision. `--dist-check` adds a two-process gloo/CPU check
of the configured strategy. Record the results here:

```
PASS  1. model builds, params finite  -> 0.265M params
PASS  2. data: batch loads  -> {'x': '(8, 96, 6) torch.float32', 'y': '(8, 24, 6) torch.float32', 'start': '(8,) torch.int64'}
PASS  3. forward pass  -> loss=1.0140
PASS  4. backward pass (all params get finite grads)  -> grad_norm=4.2482
PASS  5. overfit one batch (<= 300 steps)  -> loss 1.0140 -> 0.1008 in 10 steps
PASS  6. attention: flash == reference  -> 3 attention layers, max |diff|=2.38e-07 (tolerance 1e-04)
PASS  7. mixed precision forward/backward  -> bf16 ok, loss=1.0140

7/7 checks passed
PASS  8. distributed (ddp) 2-process check (gloo/cpu); also passed with --strategy fsdp
```
`python check_conventions.py`: 0 convention violation(s).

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
