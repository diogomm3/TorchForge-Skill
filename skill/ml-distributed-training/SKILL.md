---
name: ml-distributed-training
description: Scaffold a complete, tested, fully documented distributed PyTorch (DDP or FSDP2) training project - native model, dataset, train script, torchrun launcher - with a forward/backward smoke test, a switchable flash-attention flag, Google-style docs enforced by a checker, and Weights & Biases logging up to "everything" level (metrics, samples, gradients, histograms, activations, model graph, system stats, artifacts). Use this whenever the user wants to build, write, set up, or scale up an ML/deep-learning model or training pipeline in PyTorch, mentions multi-GPU, DDP, FSDP, torchrun, W&B/wandb logging, attention/transformers, or asks for a train.py / training script / dataset class, even if they do not say "distributed" or "skill".
---

# Distributed PyTorch model + training project

You build a working, documented training project for the user, not a sketch. The bundled template in
`assets/project_template/` is already tested (CPU/gloo 1- and 2-process DDP and FSDP2, bit-exact resume, W&B offline fallback, full logging,
local metrics file, tqdm bars, inference, flash/reference attention equivalence). Your job: find out what the user needs, replace the two model-specific files
(`model.py`, `data.py`), prove the model works, prove the project follows the conventions, and hand over a project that runs.

Why this shape: the distributed/logging/checkpoint machinery is identical for every model and is where subtle bugs live
(rank-divergent collectives, bad resume, wrong grad sync), so it ships as tested code. Only the model and data change per
project, through a small contract (docstrings at the top of `model.py` and `data.py`). Do not rewrite `train.py` from
scratch; edit it only when the user needs something the template lacks.

## Fixed conventions (never ask, never vary)

The user wants zero room for run-to-run differences, so these are decided, not options. Full rules and rationale in
`references/conventions.md`; `check_conventions.py` enforces them.

1. **Native code only.** Models are written with `torch` primitives and the project's modules. Never import
   architectures, layers, kernels or pretrained hubs from torchvision, timm, monai, transformers, flash_attn, einops, etc.
   Reading their source for reference is encouraged; then re-implement it yourself. Pretrained *weights* may be loaded from a
   local file into the native module; `from_pretrained`/`torch.hub` never.
2. **One attention implementation:** `attention.Attention`, always constructed with `use_flash=cfg.use_flash_attention`.
   The flag `--use_flash_attention true|false` (default true) selects PyTorch's flash backend (fails loudly if
   unsupported, no silent fallback) or the explicit reference implementation. Never call
   `scaled_dot_product_attention` or `nn.MultiheadAttention` directly.
3. **Google Python style everywhere:** module/class/function docstrings with `Args:`/`Returns:`/`Raises:`/`Yields:`,
   type annotations, 80 columns, sorted/grouped imports, `TODO(name):` comments, comments that explain why. Plus the
   README from the template with all ten headings filled in.
4. **Resumable by construction.** Re-running the same command resumes from the latest complete checkpoint (model,
   optimizer, scheduler, scaler, data position, per-rank RNG) and must reproduce an uninterrupted run exactly;
   `resume_test.py` proves it. SIGTERM checkpoints before exit.
5. **Everything is saved locally, not only in W&B.** Every logged scalar goes to `runs/<name>/metrics.jsonl`
   (+ `metrics.csv`, `summary.json`, `run_info.json`) so graphs can be drawn later with `plot_metrics.py` even if W&B is
   offline or gone. `--wandb_mode online` falls back to offline automatically (no key, no network, timeout) and writes
   `sync_wandb.sh` for the later upload.
6. **tqdm on rank 0 only**: epoch bar + step bar + evaluation bar in training, a batch bar in `infer.py`.
7. **Distributed-first, but world size 1 is a first-class case**: the same scripts run with `python x.py` (rank 0,
   one GPU or CPU) and `torchrun --nproc_per_node=N`, no flag changes.

## Workflow

### 1. Interview (ask before building)
Ask these in ONE batch (use AskUserQuestion when available, else a short numbered list), pre-filling sensible
defaults so the user can answer "defaults" for anything:

1. **Model type** - image classification, language model (decoder-only), text classification/encoder,
   seq2seq, segmentation, VAE/diffusion, tabular, time-series, custom, or fine-tune from a local weights file.
   Follow up for specifics once chosen (classes, vocab/context length, size).
2. **Data** - where it lives / input shape / label format; or "use synthetic placeholder".
3. **Hardware + strategy** - GPUs per node, nodes, GPU memory, none (CPU only). Recommend DDP unless the model +
   optimizer state will not fit on one GPU, then FSDP2 (see `references/distributed.md`).
4. **W&B logging level** - `minimal`, `standard`, or **`full` = everything (default and recommended)**: metrics,
   data samples/prediction tables, per-layer weight/grad norms and update ratios, weight/grad/activation
   histograms, model graph, system stats, checkpoint artifacts. Also ask for project (and entity) name, and
   online vs offline mode (online falls back to offline by itself). Read `references/wandb_logging.md` to explain costs if they hesitate.

Do not ask about the fixed conventions. If the request seems to need an external model library, explain that the
project writes it natively and proceed. If you cannot ask (unattended), take the defaults, say which you took at the
top of your result, and continue.

### 2. Scaffold
Copy `assets/project_template/` (including `attention.py`, `check_conventions.py`, `README.md`) to the user's target
directory (default `./<model>-training/`). Then:
- Read `references/model_types.md` for the chosen type and `references/conventions.md` once.
- Rewrite `model.py` (`build_model`, forward returns `{"loss", "metrics", ...}`, `fsdp_units()` for repeated blocks) natively,
  every attention layer an `attention.Attention(..., use_flash=cfg.use_flash_attention)`.
- Rewrite `data.py` (`build_datasets`, `log_samples`, `dataset_summary`, optional `predictions` for `infer.py`, optional `collate_fn`). For language models,
  seq2seq, VAE and diffusion also write `generate_samples` so W&B shows real generations, not only teacher-forced
  predictions.
- Set the config defaults that depend on the choice in `config.py` (`wandb_project`, `strategy`, `precision`, batch
  size, lr, `max_steps`); architecture hyper-parameters go in `model_args`/`data_args` defaults.
- Every function, class and module you write carries a Google-style docstring and type annotations from the start; it is
  much cheaper than fixing the checker's findings afterwards.
- Fill in `README.md` (all placeholders, all ten headings) with the real commands and details.
- If the data needs downloads you cannot do here, write the loader against the real path and keep a tiny synthetic
  fallback behind `--data_args '{"synthetic": true}'` so the pipeline can still be tested.

### 3. Prove it works and follows the rules (never skip)
Run, from the project directory, and fix until all pass:
1. `python smoke_test.py` - model builds, batch loads, forward finite, backward gives every parameter a finite gradient,
   **overfitting one batch collapses the loss**, flash == reference attention, the W&B sample hooks
   (`log_samples`, `generate_samples`) run on a real batch, mixed precision finite.
2. `python smoke_test.py --dist-check` (and `--strategy fsdp --dist-check` if FSDP was chosen) - 2-process CPU/gloo run
   verifying the wrapped model trains and ranks stay in sync.
3. `python check_conventions.py` - must print `0 convention violation(s)`.
4. `python resume_test.py` (and `--nproc 2`, plus `--extra "--strategy fsdp"` if FSDP) - must print every check as PASS:
   final weights bit-identical after stop + resume, matching losses, no duplicated steps in `metrics.jsonl`.

The overfit check runs up to 300 steps with early exit; a failure after the full budget almost always means a
model/label/loss bug, not "needs more training". Debug it; never just raise `--steps` to make it green. If the real
dataset is unavailable here, run the checks on the synthetic fallback and say so.

### 4. Short real run
Run ~50-100 steps first as a plain single process (`python train.py ...`, proves world size 1), then with the chosen `--wandb_level` in `--wandb_mode offline`, 2 processes if possible:
`torchrun --standalone --nproc_per_node=2 train.py --max_steps 60 --eval_every 30 --save_every 30 --num_workers 0 --wandb_mode offline --warmup_steps 10`,
then run the same command with a larger `--max_steps` to prove resume (`[resume] ... @ step N`). Confirm the loss
decreases, eval runs, checkpoints appear, tqdm bars show, `runs/<name>/metrics.jsonl` exists and
`python plot_metrics.py runs/<name>` writes `plots/curves.png`. Then run `python infer.py --run_name <name>` (also with
`torchrun`) and check `inference/metrics.json`. If no W&B key is set, confirm the offline fallback message and `sync_wandb.sh`. Warm-up longer than the test run makes "loss not decreasing" a false alarm.
Run the tests yourself and paste only what the files/terminal actually printed; never copy output from another run.

### 5. Hand over
Reply with: the project path; what was built (model + data in one line each); the exact commands (smoke test, checker,
single-node `./launch.sh`, multi-node, resume); the smoke-test, checker and resume-test results; where the metrics file and plots are; how to sync an offline run; and what could NOT be verified here
(GPU/NCCL speed, flash kernels on CUDA, real-dataset download, online W&B upload). Keep it short; they can read the code.

## Principles behind the template (keep them when editing)
- **Loss lives inside `forward`**, so DDP/FSDP gradient sync and `train.py` stay model-agnostic.
- **Collectives on every rank, logging on rank 0.** An FSDP forward, `all_reduce`, `param_stats` and `generate_samples`
  are collective; wrapping any of them in `if is_main` deadlocks (this actually bit during development).
- **One W&B run, owned by rank 0**; run id persisted for resume.
- **Eval is exact**: every rank evaluates its shard and sums are all-reduced.
- **Crash-safe checkpoints** via DCP + `COMPLETE` marker; works for DDP and FSDP2, any world size on reload (RNG state is restored when the world size matches).
- **`metrics.jsonl` is truncated to the restored step on resume**, so history never has duplicates.
- **Fail loudly**: non-finite gradients skip the update and alert (abort after 10 in a row); unsupported flag combinations raise.
- Everything is a CLI flag from `config.py`, so experiments are command lines, not code edits.

## Customising beyond the template
- Different optimizer/scheduler: edit `build_optimizer` / `build_scheduler` in `train.py` (keep the no-decay group).
- EMA, activation checkpointing, extra metrics: add them in `model.py` (metrics dict) rather than in `train.py` when possible.
- Streaming datasets, tensor/pipeline parallelism: not covered; say so and ask before changing the loop
  (`references/model_types.md`, "Large streaming datasets").
- DDP vs FSDP2 and pitfalls: `references/distributed.md`.

## Files
- `assets/project_template/` - `config.py`, `dist_utils.py`, `attention.py`, `wandb_logging.py`, `train.py`,
  `smoke_test.py`, `resume_test.py`, `infer.py`, `progress.py`, `metrics_log.py`, `plot_metrics.py`, `check_conventions.py`, `model.py` + `data.py` (contract stubs with a working synthetic example),
  `README.md` (template), `launch.sh`, `requirements.txt`
- `references/conventions.md` - the fixed rules (native code, attention flag, Google style, reproducibility) and what the checker enforces
- `references/model_types.md` - per-model-type playbook (data, loss, metrics, samples, gotchas)
- `references/wandb_logging.md` - what each logging level records, how to read it, FSDP caveats
- `references/distributed.md` - DDP vs FSDP2, batch-size maths, pitfalls checklist
