# Tabular classifier (PyTorch, DDP-ready, offline W&B)

Project dir: this folder. Run from here. CPU sandbox treated as the single-GPU workstation (rank 0).

## Defaults taken (unattended, no interview)
- Model: native residual MLP (8 -> 64, 2 blocks, 3 classes, ~18k params); no attention, so `use_flash_attention` defaults to false (true + fp32 would be refused on CUDA).
- Data: `data.csv`, seeded 80/20 split, train-set standardisation, stats saved to `runs/<run>/norm_stats.json`.
- DDP, fp32, 1000 steps (batch 64, 25 steps/epoch = 40 epochs), lr 2e-3, eval every 50, checkpoint every 100, `num_workers 0`.
- W&B: level `full`, mode `offline`, project `tabular-classifier`.
- Local metrics: every scalar logged (train/val, lr, grad norms, per-layer stats, activation stats, perf) is appended to `runs/<run>/metrics.jsonl` (rank 0, survives offline/disabled W&B); `export_metrics.py` -> `metrics.csv`.
- tqdm: epoch bar + batch bar (with loss/acc), eval bar, inference bar. tqdm added to the checker allowlist as an exception because you asked for it.
- Edits to the template: metrics.jsonl writer + resume truncation, tqdm bars, fixed bug where train loss/acc shown/logged were sums over `log_every` steps instead of means (found in first run: train acc 4.2), `predict.py`, `export_metrics.py`.

## Commands and real output
```
python smoke_test.py
  PASS 1-8 (model builds 0.018M params; forward loss finite; backward all grads finite;
  overfit one batch 1.6162 -> 0.0060 in 10 steps; attention check skipped (no attention); log_samples ok)
  8/8 checks passed
python smoke_test.py --dist-check
  PASS  9. distributed (ddp) 2-process check -> 2 procs, gloo/cpu: wrap + fwd/bwd + 2 SGD steps, params in sync
  9/9 checks passed
python check_conventions.py
  0 convention violation(s)
```
(Smoke tests were rerun after the final train.py fix: 8/8 and 9/9, checker 0 violations.)

Kill and resume:
```
CMD="train.py --run_name resume --max_steps 1000 --save_every 100 --eval_every 50"
torchrun --standalone --nproc_per_node=1 $CMD     # SIGKILLed after checkpoint step 300 existed
  -> checkpoints left: step_000000200, step_000000300; metrics.jsonl had 135 rows, last step 301
torchrun --standalone --nproc_per_node=1 $CMD     # exit=0
  [resume] runs/resume/checkpoints/step_000000300 @ step 300
  world=1 device=cpu strategy=ddp flash=False global_batch=64 steps=1000
  epochs: 100%|##########| 40/40
python export_metrics.py --run_name resume
  wrote runs/resume/metrics.csv: 401 rows, 110 columns   (step column unique: True, no duplicate rows from the replayed steps)
python predict.py --run_name resume --csv data.csv
  inference: 100%|##########| 16/16
  wrote 2000 predictions to runs/resume/predictions.csv
  accuracy on data.csv: 0.8800 (includes training rows)
```
From metrics.csv: step 1 train/loss 1.0792 acc 0.4375; step 1000 train/loss 0.3103 acc 0.8711; step 1000 val/loss 0.5261 val/acc 0.8025 (best val loss earlier, ~0.39 at step 250 with val acc 0.8175: it overfits after about epoch 10; lower `--max_steps` or add early stop if wanted).
Offline W&B files: `runs/resume/wandb/offline-run-*` (two dirs, same run id because of the resume). Upload later: `wandb login` then `wandb sync runs/resume/wandb/offline-run-*` (sync both dirs).

`tmp/old_runs` holds an earlier run made before the mean-logging fix (ignore; its train loss/acc values are sums). A first resume attempt used a kill that left an orphan worker; it was discarded and redone cleanly as above.

## Not verified
- Real multi-GPU/NCCL run via torchrun (only the 2-process CPU/gloo `--dist-check`; a full 2-process `train.py` run was not done), GPU speed.
- Online W&B upload (no login/internet): offline files were created, `wandb sync` not run.
- Resume with a different world size (supported by DCP, not tested). SIGTERM graceful path not exercised (only SIGKILL).
- Model has no attention, so flash/reference equivalence was skipped.
