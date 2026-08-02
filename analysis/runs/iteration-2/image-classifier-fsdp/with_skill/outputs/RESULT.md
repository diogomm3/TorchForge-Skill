# RESULT

## Choices made (user unavailable; defaults taken)
- Model: native ViT image classifier (3 classes, 32x32 RGB); 0.81M params, patch 4, dim 128, depth 4.
- Data: `data/images/<class>/*.png`, 365 files, stratified 80/20 split, flip + shift augmentation (tensor ops only); synthetic fallback via `--data_args '{"synthetic": true}'`.
- Strategy: FSDP2 (as requested), bf16. W&B: level `full`, project `shapes`, mode offline, no entity.
- Hardware: CPU only here (gloo, 2 procs); GPU count unknown, so `NPROC` is set at launch.

## Reply to user
Project: `/home/claude/ml-distributed-training-workspace/iteration-2/image-classifier-fsdp/with_skill/outputs/`

- `model.py`: native ViT (patch embed, cls token, pre-norm blocks using the project's `attention.Attention` with the `--use_flash_attention` flag); loss inside forward; blocks exposed as FSDP2 units. Scale up through `--model_args` (dim/depth/heads/img_size).
- `data.py`: in-memory PNG folder dataset with deterministic stratified split. W&B gets a table (image, true, predicted, correct, confidence, per-class probs) and captioned prediction images at step 0 (raw augmented inputs), every eval and every `sample_every`.
- W&B `full` level: scalars, grad norms, per-layer stats, histograms, activations, model graph, system stats, checkpoint artifacts, code.

Commands (from the project dir):
- `python smoke_test.py` and `python smoke_test.py --strategy fsdp --dist-check`
- `python check_conventions.py`
- single node: `NPROC=<gpus> ./launch.sh --run_name shapes1`
- multi-node: `NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<ip> ./launch.sh --run_name shapes1`
- resume: rerun the same command (`--resume auto`)
- sync later: `wandb sync runs/<run>/wandb/offline-run-*`

Results: smoke test 7/7, FSDP 2-process check passes, checker 0 violations; 60-step run then resumed to 90 steps (eval loss 0.877 -> 0.754 -> 0.716; accuracy only ~0.57 after 90 tiny CPU steps, so run the full 600 steps for real numbers). Offline W&B run contains tables and images.

Not verified here: GPU/NCCL speed, CUDA flash kernels (CPU only), online W&B upload, memory behaviour of a large model under FSDP. At 0.8M params FSDP is overhead; it is set up for the later scale-up.

## Smoke test output (python smoke_test.py)
```
PASS  1. model builds, params finite  -> 0.808M params
PASS  2. data: batch loads  -> {'image': '(8, 3, 32, 32) torch.float32', 'label': '(8,) torch.int64'}
PASS  3. forward pass  -> loss=1.0279
PASS  4. backward pass (all params get finite grads)  -> grad_norm=22.8204
PASS  5. overfit one batch (<= 300 steps)  -> loss 1.1117 -> 0.0018 in 10 steps
PASS  6. attention: flash == reference  -> 4 attention layers, max |diff|=7.45e-08 (tolerance 1e-04)
PASS  7. mixed precision forward/backward  -> bf16 ok, loss=1.0275

7/7 checks passed
```

## Dist check (python smoke_test.py --strategy fsdp --dist-check)
```
PASS  1. model builds, params finite  -> 0.808M params
PASS  2. data: batch loads  -> {'image': '(8, 3, 32, 32) torch.float32', 'label': '(8,) torch.int64'}
PASS  3. forward pass  -> loss=1.0279
PASS  4. backward pass (all params get finite grads)  -> grad_norm=22.8204
PASS  5. overfit one batch (<= 300 steps)  -> loss 1.1117 -> 0.0018 in 10 steps
PASS  6. attention: flash == reference  -> 4 attention layers, max |diff|=7.45e-08 (tolerance 1e-04)
PASS  7. mixed precision forward/backward  -> bf16 ok, loss=1.0275
[W1125 09:27:02.340310748 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:55539 (errno: 97 - Address family not supported by protocol).
[W1125 09:27:02.395214622 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:55539 (errno: 97 - Address family not supported by protocol).
PASS  8. distributed (fsdp) 2-process check  -> 2 procs, gloo/cpu, strategy=fsdp: wrap + fwd/bwd + 2 SGD steps, params in sync

8/8 checks passed
```

## Convention checker
```

0 convention violation(s)
```

## Short training run (torchrun --standalone --nproc_per_node=2 train.py --run_name short --max_steps 60 ... ) then --max_steps 90 (resume); wandb summary lines omitted
```
world=2 device=cpu strategy=fsdp flash=True global_batch=64 steps=60
[eval] step 30: acc=0.5278 loss=0.8768
[eval] step 60: acc=0.5833 loss=0.7536
--- resume ---
[resume] runs/short/checkpoints/step_000000060 @ step 60
world=2 device=cpu strategy=fsdp flash=True global_batch=64 steps=90
[eval] step 90: acc=0.5694 loss=0.7163
```
