# Result: tabular classifier on data.csv (single GPU/CPU rank 0, offline W&B)

Project dir: this folder. Run everything from here.

## Defaults taken (unattended, no interview)
- Model: residual MLP (2 blocks, width 64, dropout 0.1), 34,307 params; 8 features -> 3 classes. No attention layers, so `--use_flash_attention` is inert.
- Data: data.csv (2000 rows), fixed-seed 80/20 split (1600/400), standardised with train stats.
- Strategy DDP, bf16, wandb_level `full`, project `tabular-classifier`, wandb_mode offline by default (`--wandb_mode online` falls back to offline without a key).
- lr 3e-3, batch 64, max_steps 300, warmup 20, eval/save/hist every 50, num_workers 0.
- No GPU here, so everything ran on CPU, world size 1 (rank 0), plus 2-process gloo CPU checks.

## Commands and real printed results
- `python smoke_test.py` -> 8/8 passed. Forward loss=1.2068; backward grad_norm=5.7558, all params finite grads; overfit one batch loss 1.6452 -> 0.0040 in 10 steps; bf16 ok.
- `python smoke_test.py --dist-check` -> 9/9 passed (2 procs gloo/cpu ddp, params in sync).
- `python check_conventions.py` -> `0 convention violation(s)` (after fixing one import-order finding).
- `python resume_test.py` -> 5/5 resume checks passed (weights bit-identical, loss diff 0.00e+00, no duplicated steps).
- `python resume_test.py --nproc 2` -> 5/5 resume checks passed.
- Training, killed-and-resumed: `python train.py --run_name r1 --max_steps 100 --stop_after 60`, then the same without `--stop_after`: printed `[resume] runs/r1/checkpoints/step_000000060 @ step 60`, `[eval] step 100: acc=0.8250 loss=0.3784`. Train loss went 1.0976 (first logged) -> 0.4417 (last logged).
- `python plot_metrics.py runs/r1` -> `wrote runs/r1/plots/curves.png`.
- `python infer.py --run_name r1` -> 7 batches tqdm bar, `{"acc": 0.825, "loss": 0.3784}` on 400 val examples, saved to runs/r1/inference/metrics.json.
- `torchrun --standalone --nproc_per_node=1 train.py --run_name r2 --max_steps 30 --wandb_mode online --wandb_init_timeout 10` -> printed `no W&B credentials (set WANDB_API_KEY): falling back to OFFLINE mode; sync later with bash runs/r2/sync_wandb.sh`.

Note: 100 steps only reaches ~82% val accuracy; the default 300 steps was not run to completion.

## Where things are
- Every metric: `runs/<name>/metrics.jsonl`, `metrics.csv`, `summary.json`, `run_info.json` (also activation/weight/grad stats at full level).
- Offline W&B data: `runs/<name>/wandb/`; upload later with `WANDB_API_KEY=... bash runs/<name>/sync_wandb.sh`.
- Multi-GPU later: `NPROC=<gpus> ./launch.sh --run_name <name>`; multi-node per README.
- Resume: re-run the identical command.

## Not verified
- Real GPU/NCCL behaviour, multi-GPU speed, CUDA flash kernels (model has none anyway).
- Online W&B upload (no key/internet); `sync_wandb.sh` was not executed.
- Multi-node launch; FSDP (not chosen, not tested).
- tqdm bars verified only via captured terminal output (inference bar seen; training bars not visually inspected).
- Earlier-attempt stale files (runs/, tmp/) were removed; runs/r1, runs/r2 are from this session.

## Additional 2-process torchrun run (CPU/gloo, real output)
`torchrun --standalone --nproc_per_node=2 train.py --run_name r3 --num_workers 0 --wandb_mode offline --warmup_steps 10 --eval_every 30 --save_every 30 --max_steps 60 --stop_after 30`, then the same with `--max_steps 90`:
`[eval] step 30: acc=0.8125 loss=0.3867`; `[resume] runs/r3/checkpoints/step_000000030 @ step 30`; `[eval] step 60: acc=0.8225 loss=0.3830`; `[eval] step 90: acc=0.8250 loss=0.3805`.
`torchrun --standalone --nproc_per_node=2 infer.py --run_name r3` -> world_size 2, acc 0.825, loss 0.3805 (runs/r3/inference/metrics.json, predictions.jsonl).
