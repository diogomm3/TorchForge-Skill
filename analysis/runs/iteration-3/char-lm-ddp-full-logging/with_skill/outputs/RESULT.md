# charlm: GPT-style char LM, DDP, W&B project `charlm-test`

Unattended run, so the interview defaults were taken: language model (decoder-only), DDP, bf16 on GPU, W&B level `full`
(metrics, samples, generations, per-layer weight/grad norms, weight/grad/activation histograms, model graph, system stats,
checkpoint artifacts), project `charlm-test`, mode `online` (falls back to offline automatically), flash attention on.

## Defaults chosen
- Model: CharGPT, d_model 384, 6 layers, 6 heads, ctx 256, tied embeddings, 10.757M params (vocab from the file).
- Data: `data/input.txt` (copied), char vocab from the whole file, last 10% = validation, windows of 256 chars, train stride 128.
- Optim: AdamW lr 1e-3, cosine, 100 warmup steps, batch 64/GPU (global 256 on 4 GPUs), 5000 steps, eval every 250, bf16.
- Residual/embedding dropout 0.1; no attention-weight dropout (the flash kernel on CPU rejected dropout: "No available kernel").
- Launch on the A100 box: `NPROC=4 ./launch.sh --run_name charlm` (after `wandb login`).

## Changes to the template (bugs found while testing)
1. `train.py`: the logged `train/loss` (and other train metrics) was the SUM over `log_every` steps, not the mean (visible as loss ~28 at log_every=10).
   Now divided by the number of steps since the last log.
2. `train.py`: `DataLoader` now gets a private `generator`. Otherwise `iter(loader)` consumed the global RNG, so a model with dropout
   was not bit-exact after resume (resume test failed with dropout 0.1, passed with 0.0).
3. `data.generate_samples` uses its own generator so sampling does not touch the global RNG.

## Commands and real printed results (CPU, gloo, small models; all run from this directory)
Small-model flags used for CPU: `S='{"d_model":64,"n_layer":2,"n_head":4,"ctx":64,"dropout":0.1}'`

`python smoke_test.py --precision fp32 --model_args "$S" --data_args '{"ctx":64}' --dist-check`
```
PASS  1. model builds, params finite  -> 0.106M params
PASS  2. data: batch loads  -> {'input_ids': '(8, 64) torch.int64', 'labels': '(8, 64) torch.int64'}
PASS  3. forward pass  -> loss=3.3866
PASS  4. backward pass (all params get finite grads)  -> grad_norm=2.2094
PASS  5. overfit one batch (<= 300 steps)  -> loss 3.4220 -> 0.8165 in 30 steps
PASS  6. attention: flash == reference  -> 2 attention layers, max |diff|=8.38e-09 (tolerance 1e-04)
PASS  7. sample hooks run (log_samples / generate_samples)  -> log_samples, generate_samples ok
PASS  8. mixed precision forward/backward  -> precision=fp32, skipped
PASS  9. distributed (ddp) 2-process check  -> 2 procs, gloo/cpu, strategy=ddp: wrap + fwd/bwd + 2 SGD steps, params in sync
9/9 checks passed
```
(ln(vocab) ~ 3.4 matches the initial loss 3.39, so labels are aligned.)

`python check_conventions.py` -> `0 convention violation(s)`

`python resume_test.py --nproc {1,2} --out_dir tmp/rtN --extra "--precision fp32 --model_args '...dropout 0.1...' --data_args '{\"ctx\":64}' --batch_size 8"`
-> both: PASS final weights bit-identical; PASS train/loss matches at 20 steps (max diff 0.00e+00); PASS no duplicated steps; PASS W&B run id file present; 4/4.
(Fix 2 was applied before these final results; fix 1 only affects logged means.)

Short runs (model d_model 128, 3 layers, ctx 64, batch 16, fp32, `--wandb_mode online` with no key):
- `python train.py --run_name single --max_steps 40 --eval_every 20 --save_every 20 ...`: train/loss 3.409 (step 1) -> 2.131 (step 40); val loss 2.234 @20, 2.099 @40.
  Printed `[wandb] no W&B credentials ...: falling back to OFFLINE mode`.
- `torchrun --standalone --nproc_per_node=2 train.py --run_name ddp2 --max_steps 30 ...` then same command with `--max_steps 60`:
  printed `[resume] runs/ddp2/checkpoints/step_000000030 @ step 30`; train/loss 3.405 -> 2.014; val loss 2.153 @30, 1.991 @60.
- `python plot_metrics.py runs/ddp2` -> `wrote runs/ddp2/plots/curves.png`.
- `python infer.py --run_name ddp2 ...` (world_size 1) and `torchrun --nproc_per_node=2 infer.py ...` (world_size 2) both gave `inference/metrics.json`
  acc 0.39930555, loss 1.98553 on 468 validation windows (identical).
- Offline W&B runs and `runs/<name>/sync_wandb.sh` were written; `metrics.jsonl/csv`, `summary.json`, checkpoints exist under `runs/`.

## Not verified
- Anything on GPU: NCCL, 4xA100 throughput, bf16, CUDA flash kernel (CPU flash path and flash==reference equivalence were checked only).
- The full-size 10.8M model on CPU: the smoke test with it timed out (> 2 min) on this CPU, so the full config was only checked
  to build/forward in the first smoke run (checks 1-2 passed, 10.757M params); its overfit/backward were run only on the small model.
- Online W&B upload / dashboard rendering (no key, no network); only the offline files were produced. Run `wandb login` first, then
  `bash runs/<name>/sync_wandb.sh` for offline runs.
- FSDP (not selected). Generation quality of a model trained to convergence (only 40-60 CPU steps were run).
- Resume test with `--nproc 1` after the final train.py edit (fix 1) was not re-run; the 2-process one was.
