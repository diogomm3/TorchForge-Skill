# char-LM DDP project (old_skill) - RESULT

Project: `charlm-training/` (in this directory). Unattended, so interview defaults were taken.

## Defaults chosen
- Model: decoder-only GPT, char-level, d_model 384, 6 layers, 6 heads, ctx 256, dropout 0.1 (residual only; attention-weight dropout 0 because CPU flash has no dropout kernel), tied head, 10.77M params.
- Data: `data/input.txt`, sorted-char vocab, 90/10 contiguous split, sliding windows.
- Strategy DDP, bf16, flash attention on, lr 6e-4, batch 64/GPU (global 256 on 4 GPUs), 5000 steps.
- W&B: project `charlm-test`, level `full`, mode online by default (offline used here). No entity set.

## Commands run and real output
1. `python smoke_test.py --bs 8` (full-size model, CPU):
   8/8 passed; params 10.770M; forward loss 4.2957; grad_norm 15.88; overfit loss 3.4307 -> 0.8476 in 89 steps; flash==reference max diff 1.12e-07; both sample hooks ok; bf16 ok. (A first attempt failed with "No available kernel" from flash with attention dropout on CPU; fixed by setting attention dropout to 0.)
2. `python smoke_test.py --dist-check --bs 4 --model_args '{"d_model":64,"n_layer":2,"n_head":4,"ctx":64,"dropout":0.1}'`:
   9/9 passed, including `distributed (ddp) 2-process check -> 2 procs, gloo/cpu ... params in sync`.
3. `python check_conventions.py`: `0 convention violation(s)`.
4. Short run, 2 procs gloo (model d128/3 layers/ctx128, fp32, offline, full level):
   `torchrun --standalone --nproc_per_node=2 train.py --model_args '{"d_model":128,"n_layer":3,"n_head":4,"ctx":128,"dropout":0.1}' --batch_size 16 --precision fp32 --num_workers 0 --wandb_mode offline --wandb_level full --run_name short --out_dir runs --warmup_steps 10 --eval_every 30 --save_every 30 --hist_every 30 --sample_every 30 --eval_batches 5 --max_steps 60`
   Eval: step 30 loss 2.2233 acc 0.3616; step 60 loss 2.1256 acc 0.3657. Offline W&B run written, activation stats logged.
5. Same command with `--max_steps 90`: printed `[resume] runs/short/checkpoints/step_000000060 @ step 60`, then `[eval] step 90: acc=0.3860 loss=2.0763`. Checkpoints step_60 and step_90 and final_model.pt were produced (step_60 was deleted afterwards to save space).

Launch on the 4xA100 box: `cd charlm-training && python smoke_test.py && NPROC=4 ./launch.sh --run_name charlm --wandb_project charlm-test` (after `wandb login`).

## Not verified
- GPU/NCCL run, speed, memory at the real 10.8M-param size with bs 64 on A100.
- CUDA flash kernel (CPU flash only), bf16 on GPU in the training loop.
- Online W&B upload (offline only; sync with `wandb sync runs/short/wandb/offline-run-*`). Contents of the dashboards (histograms, samples) not viewed.
- The full-size model was only smoke-tested, not trained; short runs used a smaller model.
- FSDP not tested (not needed).
