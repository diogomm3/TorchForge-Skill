# Result

## Choices I made (could not ask; took defaults)
- Model: decoder-only GPT, char-level, 6 layers / d=256 / 8 heads / ctx 256 (4.8M params, "small"). Vocab = chars in input.txt; last 10% held out for validation.
- Strategy: DDP, 4 processes (model is tiny; FSDP unnecessary). bf16 on GPU, batch_size 64 per GPU (global 256), lr 1e-3 cosine, 5000 steps.
- W&B: level `full`, project `charlm-test`, online mode (offline used for tests here), no entity set (your default entity).

## Reply to user
Project is in `/home/claude/ml-distributed-training-workspace/iteration-1/char-lm-ddp-full-logging/with_skill/outputs/`.

- `model.py`: small GPT (causal SDPA attention, tied embeddings, GPT-2 init). `data.py`: char-level sliding windows over `input.txt` (offset-by-one labels), 90/10 train/val split, W&B sample table (input / target / argmax prediction per window).
- Distributed + logging machinery is the tested DDP/FSDP2 template: exact all-reduced eval, crash-safe resumable checkpoints, rank-0 W&B run. `full` logging = metrics, samples, per-layer weight/grad norms and update ratios, weight/grad/activation histograms, model graph, system stats, checkpoint artifacts.

Commands:
```
python smoke_test.py --dist-check --bs 4 --steps 120 --batch_size 4
wandb login
NPROC=4 ./launch.sh              # launch on the 4xA100 box (resumes automatically if rerun)
```

Verification: forward, backward (all params finite grads), overfit-one-batch, bf16, and 2-process DDP all PASS (7/7). Worth knowing: with the default 40-step overfit check, the full-size model failed (3.44 -> 2.44, stuck on the unigram plateau). The 2-layer variant overfit fine (3.44 -> 0.18) and 80/120 steps on the full model gives 0.31/0.07, so labels/loss/grads are right; 40 steps was just too short. I ran the check with `--steps 120`. A 60-step 2-process run with full logging went eval loss 2.00 (step 30) -> 1.86 (step 60) from init ~3.4; checkpoints were written and a second invocation printed `[resume] ... @ step 60` and continued to 70.

Not verified here (no GPU/internet): NCCL/A100 speed and bf16 throughput, memory at batch 64 x ctx 256 (lower `--batch_size` if OOM, unlikely), online W&B upload (only offline runs; the run dir is under `runs/smoke/wandb`), and full-logging overhead (raise `--hist_every` if it slows training). The test runs used fp32, batch 8, 5 eval batches, so absolute loss numbers are not representative of a real run. Only 60-70 steps, so no claims about final quality or sample text.

## Terminal output: smoke test (first attempt with defaults, 40-step overfit; the failure and diagnosis)
```
$ python smoke_test.py --batch_size 4
PASS  1. model builds, params finite  -> 4.798M params
PASS  2. data: batch loads  -> {'input_ids': '(8, 256) torch.int64', 'labels': '(8, 256) torch.int64'}
PASS  3. forward pass  -> loss=3.5401
PASS  4. backward pass (all params get finite grads)  -> grad_norm=11.6381
FAIL  5. overfit one batch (40 steps)  -> AssertionError: loss 3.4394 -> 2.4437 after 40 steps on ONE batch; expected < 50% of initial. Check labels/loss/masking/lr.
PASS  6. mixed precision forward/backward  -> bf16 ok, loss=3.5399

5/6 checks passed
(diagnosis runs: --steps 80 -> 0.3141 PASS; --steps 120 -> 0.0740 PASS; 2-layer ctx-64 model, 40 steps: 3.4425 -> 0.1829 PASS 6/6)
```

## Terminal output: smoke test (final, verbatim)
```
$ python smoke_test.py --dist-check --bs 4 --steps 120 --batch_size 4
PASS  1. model builds, params finite  -> 4.798M params
PASS  2. data: batch loads  -> {'input_ids': '(4, 256) torch.int64', 'labels': '(4, 256) torch.int64'}
PASS  3. forward pass  -> loss=3.5384
PASS  4. backward pass (all params get finite grads)  -> grad_norm=11.7511
PASS  5. overfit one batch (120 steps)  -> loss 3.4511 -> 0.0740
PASS  6. mixed precision forward/backward  -> bf16 ok, loss=3.5382
PASS  7. distributed (ddp) 2-process check  -> 2 procs, gloo/cpu, strategy=ddp: wrap + fwd/bwd + 2 SGD steps, params in sync

7/7 checks passed
```

## Terminal output: short 2-process DDP training run + resume (verbatim, wandb summary tables included)
```
$ torchrun --standalone --nproc_per_node=2 train.py --max_steps 60 --batch_size 8 --warmup_steps 10 --eval_every 30 --save_every 30 --eval_batches 5 --hist_every 30 --sample_every 30 --log_every 5 --num_workers 0 --wandb_mode offline --wandb_level full --out_dir runs --run_name smoke --precision fp32 --log_checkpoint_artifacts false
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/smoke/wandb/offline-run-20261124_105148-v6596p3p
wandb: View this run in the terminal with `wandb leet`
wandb: WARNING Symlinked 1 file into the W&B run directory; call wandb.save again to sync new files.
wandb: logging graph, to disable use `wandb.watch(log_graph=False)`
world=2 device=cpu strategy=ddp global_batch=16 steps=60
[eval] step 30: acc=0.3588 loss=2.0028
[eval] step 60: acc=0.4064 loss=1.8599
wandb: 
wandb: Run history:
wandb: act_absmax/blocks.0.fc_proj ▁█
wandb:     act_absmax/blocks.0.ln1 █▁
wandb:     act_absmax/blocks.0.ln2 █▁
wandb:     act_absmax/blocks.0.qkv ▁█
wandb:      act_absmax/blocks.1.fc ▁█
wandb:     act_absmax/blocks.1.ln1 █▁
wandb:    act_absmax/blocks.1.proj ▁█
wandb: act_absmax/blocks.2.fc_proj ▁█
wandb:     act_absmax/blocks.2.ln1 █▁
wandb:     act_absmax/blocks.2.ln2 █▁
wandb:                        +264 ...
wandb: 
wandb: Run summary:
wandb: act_absmax/blocks.0.fc_proj 0.9375
wandb:     act_absmax/blocks.0.ln1 4.4903
wandb:     act_absmax/blocks.0.ln2 4.47092
wandb:     act_absmax/blocks.0.qkv 1.81481
wandb:      act_absmax/blocks.1.fc 2.60961
wandb:     act_absmax/blocks.1.ln1 3.68107
wandb:    act_absmax/blocks.1.proj 0.26341
wandb: act_absmax/blocks.2.fc_proj 0.95479
wandb:     act_absmax/blocks.2.ln1 3.82677
wandb:     act_absmax/blocks.2.ln2 3.8529
wandb:                        +278 ...
wandb: 
wandb: You can sync this run to the cloud by running:
wandb: wandb sync runs/smoke/wandb/offline-run-20261124_105148-v6596p3p
wandb: Find logs at: runs/smoke/wandb/offline-run-20261124_105148-v6596p3p/logs

=== second invocation (resume, --max_steps 70) ===
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/smoke/wandb/offline-run-20261124_105235-v6596p3p
wandb: View this run in the terminal with `wandb leet`
wandb: WARNING Symlinked 1 file into the W&B run directory; call wandb.save again to sync new files.
wandb: logging graph, to disable use `wandb.watch(log_graph=False)`
[resume] runs/smoke/checkpoints/step_000000060 @ step 60
world=2 device=cpu strategy=ddp global_batch=16 steps=70
[eval] step 70: acc=0.4165 loss=1.8253
wandb: 
wandb: Run history:
wandb: act_absmax/blocks.0.fc_proj ▁
wandb:     act_absmax/blocks.0.ln1 ▁
wandb:     act_absmax/blocks.0.ln2 ▁
wandb:     act_absmax/blocks.0.qkv ▁
wandb:      act_absmax/blocks.1.fc ▁
wandb:     act_absmax/blocks.1.ln1 ▁
wandb:    act_absmax/blocks.1.proj ▁
wandb: act_absmax/blocks.2.fc_proj ▁
wandb:     act_absmax/blocks.2.ln1 ▁
wandb:     act_absmax/blocks.2.ln2 ▁
wandb:                        +264 ...
wandb: 
wandb: Run summary:
wandb: act_absmax/blocks.0.fc_proj 1.21746
wandb:     act_absmax/blocks.0.ln1 4.39569
wandb:     act_absmax/blocks.0.ln2 4.13563
wandb:     act_absmax/blocks.0.qkv 2.18983
wandb:      act_absmax/blocks.1.fc 2.72018
wandb:     act_absmax/blocks.1.ln1 4.17526
wandb:    act_absmax/blocks.1.proj 0.50592
wandb: act_absmax/blocks.2.fc_proj 0.9763
wandb:     act_absmax/blocks.2.ln1 3.84331
wandb:     act_absmax/blocks.2.ln2 3.83589
wandb:                        +278 ...
wandb: 
wandb: You can sync this run to the cloud by running:
wandb: wandb sync runs/smoke/wandb/offline-run-20261124_105235-v6596p3p
wandb: Find logs at: runs/smoke/wandb/offline-run-20261124_105235-v6596p3p/logs

checkpoints
final_model.pt
model_architecture.txt
wandb
wandb_run_id.txt
```
