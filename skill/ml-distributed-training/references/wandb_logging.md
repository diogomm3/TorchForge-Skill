# W&B logging reference

`wandb_logging.py` implements three levels, selected with `--wandb_level`. Offer these to the user
and **default to `full`** ("everything") - the user asked for the most logging possible. Tell them the
costs so the choice is informed.

| Level | What is logged | Overhead |
|---|---|---|
| `minimal` | train loss/metrics, lr, eval metrics | ~0 |
| `standard` | + grad norm (pre-clip) & clip rate, samples/s, step/data time, data-wait fraction, GPU memory, eval sample tables, model summary + parameter table, checkpoint artifacts, env info (torch/CUDA/git commit/world size) | <1% |
| `full` | + per-parameter weight norm, grad norm, update/weight ratio; weight, gradient and activation **histograms**; activation mean/std/abs-max/zero-fraction; `wandb.watch` (gradients, parameters, model graph); train-batch samples at step 0 and every `sample_every`; per-rank step-time + straggler ratio; loss scale; non-finite-gradient counts + alerts; per-param-group LR; code snapshot; dataset summary; crash/preemption alerts | 1-5% with defaults (`hist_every=250`); raise `hist_every` for huge models |

## What each family of keys tells you
- `train/loss`, `val/loss`: the obvious. `train/clipped` near 1.0 means the clip threshold or LR is wrong.
- `grad_norm/<param>`: vanishing (1e-8) or exploding layers. `grad/layers_with_zero_grad` > 0 = dead/unused parameters.
- `update_ratio/<param>`: `lr * ||g|| / ||w||`; healthy is roughly 1e-4..1e-2. Far above -> LR too high for that layer; far below -> it is not learning.
- `hist_weights/*`, `hist_grads/*`: drift, saturation, dead units (spike at 0).
- `act_*` / `hist_act/*`: exploding/vanishing activations, dead ReLUs (`act_zero_frac` ~1), missing normalisation.
- `perf/data_wait_frac`: high (> 0.1) => dataloader-bound; raise `num_workers`/`prefetch_factor`, pre-tokenise, cache.
- `perf/straggler_ratio`: > 1.2 sustained => one rank is slow (bad node, uneven data, thermal throttling).
- `mem/*`: allocated vs reserved vs peak; peak near capacity => reduce batch or enable FSDP/activation checkpointing.
- System metrics (GPU util, power, temperature, network, CPU) are collected by W&B automatically.

## Samples
`data.log_samples(batch, outputs, n)` returns `{name: wandb.Table | [wandb.Image...] | wandb.Html | wandb.Audio ...}`.
It is called (a) at step 0 with `outputs=None` on a raw training batch - to eyeball inputs/labels before spending
GPU hours, (b) at every eval with model predictions, (c) every `sample_every` steps on a training micro-batch. Use `wandb.Table` with media columns
(`wandb.Image`, `wandb.Audio`) so rows can be sorted/filtered in the UI. Keep n small (<= 32) - tables are uploaded in full.
For models where predictions are not the interesting output (LMs, seq2seq, VAE, diffusion) also implement
`data.generate_samples(model, batch, n, device)`: it runs on every rank through the wrapped model (so it is FSDP-safe),
and only rank 0's returned media are logged under `val_samples/`.
See `model_types.md` for what to show per model type.

## Sharded (FSDP2) specifics
- `wandb.watch` is skipped (hooks cannot see full tensors); the custom `param_stats` replaces it: norms are
  exact (shard-local squared sums are all-reduced), **histograms are of rank 0's shard only** (a
  representative sample, not the whole tensor). Say so if the user asks.
- `param_stats` and `rank_timing` contain collectives; every rank must call them. `train.py` already does.
- Never run a model forward on rank 0 only (e.g. for samples): FSDP forward is collective and will hang.

## Multi-process rules
Only rank 0 owns the W&B run (one run, not N). To see all ranks' system metrics use
`wandb.init(settings=wandb.Settings(mode="shared", x_primary=...))` - mention it only if the user needs per-node GPU charts.

## Resuming
The run id is saved in `<out_dir>/<run>/wandb_run_id.txt` and reused with `resume="allow"`, so a restarted job
continues the same W&B run and charts.

## Offline / air-gapped
`--wandb_mode offline` writes under `<out_dir>/<run>/wandb/offline-run-*`; upload later with `wandb sync <dir>`.
`--wandb_mode disabled` turns every logger call into a no-op (used by tests/CI).

## Artifacts
Checkpoint directories are uploaded as `model` artifacts every `save_every` steps with alias `step-N` (turn off with
`--log_checkpoint_artifacts false` for very large models - they are re-uploaded in full each time), and the
consolidated `final_model.pt` is logged with aliases `latest`, `final`.

## Offline fallback and local records

- `--wandb_mode online` tries a normal `wandb.init`; with no `WANDB_API_KEY`/saved login, no network or an
  init timeout (`--wandb_init_timeout`, default 60 s) it switches to `offline` automatically, prints why, and writes
  `runs/<name>/sync_wandb.sh`. Upload later with `bash runs/<name>/sync_wandb.sh` (needs network + key); running it
  twice is safe. Use `--wandb_mode offline` to skip the online attempt, `disabled` for no W&B at all.
- A connection lost AFTER a successful online start is buffered by the wandb service in `runs/<name>/wandb/` and synced
  when the network returns, or with `wandb sync`.
- Independent of W&B, `WandbLogger.log` appends every scalar to `runs/<name>/metrics.jsonl` (rank 0). Histograms,
  images and tables are W&B-only. `metrics.csv` (one row per step), `summary.json` and `run_info.json` are written
  too. `plot_metrics.py runs/<name>` draws curves from the file.
- Resume keeps the same W&B run id (`wandb_run_id.txt`), also for offline runs; local metrics are cut back to the
  restored step.
