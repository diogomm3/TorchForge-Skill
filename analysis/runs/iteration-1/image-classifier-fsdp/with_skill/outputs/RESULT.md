# Choices taken (user unavailable; defaults used)
- Model: hand-written ViT (patch 4, dim 64, depth 4, heads 4, 0.207M params); no torchvision installed so no CNN backbone. Scale via --model_args.
- Data: PNGs read with PIL into memory; classes = sorted folder names (circle, square, triangle); 360 images; deterministic stratified 85/15 train/val split; random h-flip on train only.
- Strategy: FSDP2 default (as requested); precision bf16 default (fp32 used in the CPU run); wandb project `shapes`, mode offline, level full.
- Hardware assumed: CPU only here (gloo), GPU later.

# Final reply
Project: /home/claude/ml-distributed-training-workspace/iteration-1/image-classifier-fsdp/with_skill/outputs/

Built: `model.py` (ViT with `fsdp_units()` = transformer blocks), `data.py` (folder dataset + W&B sample tables with images, true/pred label, confidence, per-class probs; raw inputs logged at step 0, predictions at every eval/sample step), plus the tested train.py / config.py / wandb_logging.py / smoke_test.py / launch.sh template. Config defaults: FSDP2, project `shapes`, offline, wandb_level=full (metrics, samples, per-layer norms, weight/grad/activation histograms, model graph, system stats, checkpoint artifacts).

Commands: see README.md. Smoke test: `python smoke_test.py`; `python smoke_test.py --strategy fsdp --dist-check`. Train: `torchrun --standalone --nproc_per_node=2 train.py` (or `./launch.sh` on GPUs). Resume: rerun same command. Sync: `wandb sync runs/<run>/wandb/offline-run-*`.

Results: all smoke checks pass (fwd/bwd finite, overfit 1.434 -> 0.0002, bf16 ok, 2-proc FSDP and DDP in sync). 60-step 2-process FSDP run: val loss 0.796 (step 30) -> 0.740 (step 60), acc 0.59 -> 0.67; checkpoints written; second invocation printed `[resume] ... @ step 60` and continued to step 70 (acc 0.72). Offline W&B run contains image/prediction tables.

Not verified: GPU/NCCL behaviour and speed, bf16 on GPU, online W&B upload, torch.compile. Note the dataset is tiny (306 train images) so 0.2M-param model is only a pipeline check; the tiny run is under-trained by design. Dropout is not exposed yet; add it when scaling.

# Terminal output: smoke test (default, then --dist-check fsdp, then ddp)
```
PASS  1. model builds, params finite  -> 0.207M params
PASS  2. data: batch loads  -> {'image': '(8, 3, 32, 32) torch.float32', 'label': '(8,) torch.int64'}
PASS  3. forward pass  -> loss=1.1559
PASS  4. backward pass (all params get finite grads)  -> grad_norm=14.1764
PASS  5. overfit one batch (40 steps)  -> loss 1.4340 -> 0.0002
PASS  6. mixed precision forward/backward  -> bf16 ok, loss=1.1544

6/6 checks passed
---
6/6 checks passed
PASS  7. distributed (fsdp) 2-process check  -> 2 procs, gloo/cpu, strategy=fsdp: wrap + fwd/bwd + 2 SGD steps, params in sync
7/7 checks passed
PASS  7. distributed (fsdp) 2-process check  -> 2 procs, gloo/cpu, strategy=fsdp: wrap + fwd/bwd + 2 SGD steps, params in sync
PASS  7. distributed (ddp) 2-process check  -> 2 procs, gloo/cpu, strategy=ddp: wrap + fwd/bwd + 2 SGD steps, params in sync
```

# Terminal output: short training run (60 steps, then resume to 70); socket warnings and wandb history bars trimmed
```
W1124 10:50:07.231000 570 dist-packages/torch/distributed/run.py:982] 
W1124 10:50:07.231000 570 dist-packages/torch/distributed/run.py:982] *****************************************
W1124 10:50:07.231000 570 dist-packages/torch/distributed/run.py:982] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W1124 10:50:07.231000 570 dist-packages/torch/distributed/run.py:982] *****************************************
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/short/wandb/offline-run-20261124_105010-q7ja0egz
wandb: View this run in the terminal with `wandb leet`
wandb: WARNING Symlinked 1 file into the W&B run directory; call wandb.save again to sync new files.
world=2 device=cpu strategy=fsdp global_batch=64 steps=60
[eval] step 30: acc=0.5926 loss=0.7963
wandb: Adding directory to artifact (runs/short/checkpoints/step_000000030)... Done. 0.0s
[eval] step 60: acc=0.6667 loss=0.7396
wandb: Adding directory to artifact (runs/short/checkpoints/step_000000060)... Done. 0.0s
wandb: Run history:
wandb: Run summary:
wandb: You can sync this run to the cloud by running:
wandb: wandb sync runs/short/wandb/offline-run-20261124_105010-q7ja0egz
wandb: Find logs at: runs/short/wandb/offline-run-20261124_105010-q7ja0egz/logs
=== second invocation (resume) ===
W1124 10:50:25.328000 569 dist-packages/torch/distributed/run.py:982] 
W1124 10:50:25.328000 569 dist-packages/torch/distributed/run.py:982] *****************************************
W1124 10:50:25.328000 569 dist-packages/torch/distributed/run.py:982] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W1124 10:50:25.328000 569 dist-packages/torch/distributed/run.py:982] *****************************************
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/short/wandb/offline-run-20261124_105028-q7ja0egz
wandb: View this run in the terminal with `wandb leet`
wandb: WARNING Symlinked 1 file into the W&B run directory; call wandb.save again to sync new files.
[resume] runs/short/checkpoints/step_000000060 @ step 60
world=2 device=cpu strategy=fsdp global_batch=64 steps=70
[eval] step 70: acc=0.7222 loss=0.7313
wandb: Adding directory to artifact (runs/short/checkpoints/step_000000070)... Done. 0.0s
wandb: Run history:
wandb: Run summary:
wandb: You can sync this run to the cloud by running:
wandb: wandb sync runs/short/wandb/offline-run-20261124_105028-q7ja0egz
wandb: Find logs at: runs/short/wandb/offline-run-20261124_105028-q7ja0egz/logs
```
