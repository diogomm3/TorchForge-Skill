# RESULT

## Choices I made (you weren't available)
- **FSDP2** (`fully_shard`), not legacy FSDP1: per-block sharding (ResBlock / ViTBlock) then root. Model is built on the `meta` device, sharded, then materialized, so the full model never has to fit on one device. Works under `torchrun` (gloo on CPU, nccl on GPU) or plain `python` (world size 1).
- Models: `--model vit` (default, patch 4, configurable dim/depth/heads) or `--model cnn` (small ResNet, GroupNorm instead of BatchNorm so there are no cross-rank batch stats). Hand-written, since torchvision isn't installed.
- Data: whole set (120 imgs x 3 classes) decoded into RAM; stratified 80/20 split (seed 0); normalization stats from the train split; augmentation is a random shift of up to 2px only (no flips, since class semantics may matter later). Eval is sharded across ranks without duplicate padding.
- AdamW (no decay on norms/biases), linear warmup + cosine, grad clip 1.0 (DTensor-aware), optional `--bf16` FSDP mixed precision (untested here, CPU only).
- wandb project `shapes`, offline, rank 0 only. Logged: full config, param count, world size, class counts, train image preview, train loss/acc (all-reduced across ranks), grad norm, LR, step time, img/s, GPU memory (if CUDA), val loss/acc, per-class val acc, confusion matrix, and a **samples table** (fixed balanced val images, true vs pred, confidence, per-class probs, image thumbnails) logged at init and after every epoch so you can watch predictions evolve. Final full (unsharded) checkpoint to `runs/<name>/model.pt`.

## Bug caught during testing
First training run gave NaN loss: after `to_empty()` on the meta model, `nn.MultiheadAttention` has no `reset_parameters`, so its weights were uninitialized memory. Fixed with explicit init plus a finite-params assert after init.

## Caveats
- Everything ran on CPU/gloo with 2 processes, so GPU-specific paths (nccl, bf16, memory logging) are untested.
- DTensor RNG on a CPU mesh warns about incomplete support; on CPU, sharded init randomness may not be perfectly rank-decorrelated. GPU is fine.
- Smoke runs are tiny (36 steps), so accuracy (~45-64%) means nothing; the goal was plumbing. Not yet verified: that the model actually learns well on the full run, so run more epochs (e.g. `--epochs 30`).
- Not yet done for scale-up: activation checkpointing, DataLoader workers/prefetch, sharded (DCP) checkpoints and resume. Full-state-dict saving gathers everything to rank 0 and will not scale to huge models.
- Wandb offline data is in `runs/smoke/wandb` and `runs/smoke_cnn/wandb`.

## Test: forward/backward (`torchrun --nproc_per_node=2 test_forward_backward.py`)
It checks that FSDP loss and gradients match an unsharded copy with identical weights, that all params are sharded, and that grads are finite.
```
[cnn] world=2 sharded_params=25/25 loss=1.08977 ref_loss=1.08977 max_grad_diff_vs_unsharded=0.00e+00 OK
[vit] world=2 sharded_params=32/32 loss=1.16624 ref_loss=1.16624 max_grad_diff_vs_unsharded=0.00e+00 OK
ALL PASSED
```

## Short training run: ViT (`torchrun --nproc_per_node=2 train.py --model vit --dim 64 --depth 2 --epochs 4 --max_steps 40 --batch_size 16 --log_every 4 --out runs/smoke`)
```
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/smoke/wandb/offline-run-20261124_005417-46qxm3wc
wandb: View this run in the terminal with `wandb leet`
world=2 device=cpu params=107,651 train=288 val=72 steps=36
step 4/36 loss 1.1014 acc 0.344 gn 2.744 lr 4.00e-04 440 img/s
step 8/36 loss 1.2138 acc 0.375 gn 4.354 lr 8.00e-04 424 img/s
[epoch 0] val loss 1.0978 acc 0.458 per-class [0.0, 0.5, 0.875]
step 12/36 loss 0.9543 acc 0.562 gn 1.662 lr 9.96e-04 405 img/s
step 16/36 loss 1.1072 acc 0.438 gn 4.000 lr 9.11e-04 352 img/s
[epoch 1] val loss 1.0138 acc 0.472 per-class [0.0, 0.417, 1.0]
step 20/36 loss 0.9719 acc 0.500 gn 2.605 lr 7.32e-04 296 img/s
step 24/36 loss 1.0759 acc 0.438 gn 2.176 lr 5.00e-04 852 img/s
[epoch 2] val loss 1.0042 acc 0.458 per-class [0.125, 0.375, 0.875]
step 28/36 loss 0.9220 acc 0.562 gn 1.879 lr 2.68e-04 319 img/s
step 32/36 loss 0.9157 acc 0.500 gn 1.676 lr 8.85e-05 271 img/s
step 36/36 loss 0.9408 acc 0.344 gn 5.554 lr 3.65e-06 523 img/s
[epoch 3] val loss 0.9871 acc 0.444 per-class [0.042, 0.542, 0.75]
saved runs/smoke/model.pt
wandb: 
wandb: Run history:
wandb:              epoch ▁▂▃▄▅▅▆▇█
wandb:          epoch_idx ▁▃▆█
wandb: perf/samples_per_s ▃▃▃▂▁█▂▁▄
wandb:   perf/step_time_s ▄▄▅▆▇▁▆█▃
wandb:               step ▁▁▂▃▃▃▃▄▅▅▅▆▆▆▆▇███
wandb:          train/acc ▁▂█▄▆▄█▆▁
wandb:    train/grad_norm ▃▆▁▅▃▂▁▁█
wandb:         train/loss ▅█▂▅▂▅▁▁▂
wandb:           train/lr ▄▇█▇▆▅▃▂▁
wandb:            val/acc ▅█▅▁
wandb:                 +4 ...
wandb: 
wandb: Run summary:
wandb:              epoch 4
wandb:          epoch_idx 3
wandb:      final/val_acc 0.44444
wandb:     final/val_loss 0.98711
wandb:           n_params 107651
wandb: perf/samples_per_s 522.58144
wandb:   perf/step_time_s 0.06123
wandb:               step 36
wandb:       total_time_s 3.89345
wandb:          train/acc 0.34375
wandb:                 +9 ...
wandb: 
wandb: You can sync this run to the cloud by running:
wandb: wandb sync runs/smoke/wandb/offline-run-20261124_005417-46qxm3wc
wandb: Find logs at: runs/smoke/wandb/offline-run-20261124_005417-46qxm3wc/logs
```

## Short training run: CNN (`--model cnn --epochs 3 --max_steps 30 --batch_size 16 --log_every 5 --out runs/smoke_cnn`)
```
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/smoke_cnn/wandb/offline-run-20261124_005434-un7ox4r1
wandb: View this run in the terminal with `wandb leet`
world=2 device=cpu params=307,363 train=288 val=72 steps=27
step 5/27 loss 1.1020 acc 0.312 gn 1.598 lr 5.00e-04 135 img/s
[epoch 0] val loss 1.0657 acc 0.375 per-class [1.0, 0.125, 0.0]
step 10/27 loss 1.0332 acc 0.344 gn 1.123 lr 1.00e-03 138 img/s
step 15/27 loss 0.9799 acc 0.500 gn 1.504 lr 8.70e-04 160 img/s
[epoch 1] val loss 0.8906 acc 0.639 per-class [0.0, 1.0, 0.917]
step 20/27 loss 0.8647 acc 0.656 gn 6.743 lr 4.54e-04 131 img/s
step 25/27 loss 0.7157 acc 0.562 gn 9.254 lr 7.49e-05 133 img/s
step 27/27 loss 0.6666 acc 0.719 gn 1.931 lr 8.51e-06 149 img/s
[epoch 2] val loss 0.7271 acc 0.639 per-class [0.0, 0.917, 1.0]
saved runs/smoke_cnn/model.pt
wandb: 
wandb: Run history:
wandb:              epoch ▁▃▄▆▇█
wandb:          epoch_idx ▁▅█
wandb: perf/samples_per_s ▂▃█▁▂▅
wandb:   perf/step_time_s ▇▆▁█▇▃
wandb:               step ▁▁▂▃▃▄▅▆▆▆▇███
wandb:          train/acc ▁▂▄▇▅█
wandb:    train/grad_norm ▁▁▁▆█▂
wandb:         train/loss █▇▆▄▂▁
wandb:           train/lr ▄█▇▄▁▁
wandb:            val/acc ▁██
wandb:                 +4 ...
wandb: 
wandb: Run summary:
wandb:              epoch 3
wandb:          epoch_idx 2
wandb:      final/val_acc 0.63889
wandb:     final/val_loss 0.7271
wandb:           n_params 307363
wandb: perf/samples_per_s 148.9557
wandb:   perf/step_time_s 0.21483
wandb:               step 27
wandb:       total_time_s 7.56957
wandb:          train/acc 0.71875
wandb:                 +9 ...
wandb: 
wandb: You can sync this run to the cloud by running:
wandb: wandb sync runs/smoke_cnn/wandb/offline-run-20261124_005434-un7ox4r1
wandb: Find logs at: runs/smoke_cnn/wandb/offline-run-20261124_005434-un7ox4r1/logs
```
