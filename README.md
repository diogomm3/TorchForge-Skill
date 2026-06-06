# ml-distributed-training (Claude skill) + evaluation record

A Claude skill that scaffolds a tested, fully documented **distributed PyTorch** training project
(DDP or FSDP2, also works with one process / one GPU), with Weights & Biases logging up to "everything" level.
This repository holds the skill, the evaluation runs used to develop it, and the analysis.

## Layout

| Path | Content |
|------|---------|
| `skill/ml-distributed-training/` | The skill: `SKILL.md`, `references/`, `assets/project_template/` (the tested project template), `evals/` (test cases and assertions). |
| `dist/ml-distributed-training.skill` | Packaged skill, ready to install in Claude. |
| `analysis/runs/iteration-{1,2,3}/` | Outputs, `grading.json`, `benchmark.md/json` of each evaluation round (large artifacts removed: `*.pt`, checkpoints, wandb dirs, datasets). |
| `analysis/viewers/review-iteration-N.html` | Standalone review viewers (open in a browser). |
| `analysis/baseline-skill-v1/` | The earlier skill version used as baseline in iteration 3. |
| `analysis/scripts/` | Scripts that graded iterations 2 and 3. |

## What the skill guarantees

* **Native code only**: no `monai`/`timm`/`torchvision`/`transformers`/`flash_attn`/... imports; one attention module with a
  `use_flash_attention` flag (PyTorch's built-in flash backend vs. an explicit reference implementation).
* **Google Python style** documentation, enforced by `check_conventions.py` (must report `0 convention violation(s)`).
* **Tested before training**: `smoke_test.py` (forward, backward, overfit one batch, flash == reference, sample hooks,
  mixed precision, 2-process distributed check).
* **Resumable, exactly**: checkpoints hold model/optimizer/scheduler/scaler/data position/per-rank RNG;
  `resume_test.py` shows bit-identical weights after stop + resume (1 process, 2-process DDP, 2-process FSDP).
* **W&B levels** minimal/standard/full; `online` falls back to `offline` automatically and writes `sync_wandb.sh`.
* **Local records**: `metrics.jsonl`, `metrics.csv`, `summary.json`, `run_info.json`; `plot_metrics.py` draws curves.
* **tqdm** on rank 0 for epochs, steps, evaluation and inference (`infer.py`).
* **World size 1 is first class**: same scripts with `python train.py` or `torchrun --nproc_per_node=N`.

## Install / use

Upload `dist/ml-distributed-training.skill` to Claude (Settings > Capabilities > Skills), or copy
`skill/ml-distributed-training/` into your skills folder (e.g. `~/.claude/skills/`). To use the template without Claude:

```bash
cp -r skill/ml-distributed-training/assets/project_template my_project && cd my_project
pip install -r requirements.txt
python smoke_test.py && python check_conventions.py && python resume_test.py
python train.py --wandb_mode offline          # single process
torchrun --standalone --nproc_per_node=4 train.py
```

## Evaluation summary

Pass rates come from assertion lists in `skill/ml-distributed-training/evals/*/graders/`.

| Round | Cases | Compared | Result |
|-------|-------|----------|--------|
| 1 | char-LM (DDP), image classifier (FSDP), sensor forecast (vague request) | skill vs no skill | 98% vs 79% |
| 2 | same three, after adding native-only / flash flag / Google-style rules | skill only (no baseline run) | all assertions passed |
| 3 | char-LM (DDP), single-GPU tabular classifier (offline, resume, metrics file) | new skill vs old skill (`baseline-skill-v1`) | 100% vs 86% |

## Caveats

* Everything was run on CPU (gloo). **Untested**: CUDA flash kernel, NCCL speed, bf16 on GPU, online W&B upload.
* Iteration 3 was graded by a script (`analysis/scripts/grade_it3.py`) that checks files and each run's `RESULT.md`,
  not by an independent grader agent. Token/time figures were not captured for iterations 2 and 3.
* Iteration-1 baseline runs were partly contaminated by a shared `/tmp`; iteration 2+ forbade it.
* Resume is bit-exact for the same world size and strategy only.
* "Flash attention" means PyTorch's built-in SDPA flash backend (the `flash-attn` package is excluded by the native-code rule).
* Some agent-created `tmp/` folders were not deletable and are excluded from this repo.
