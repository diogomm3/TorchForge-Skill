# Result

## Choices I made (you were unavailable, so I took the skill defaults)
- Model type: time-series forecasting, 6 sensors, context 96 steps -> horizon 24 steps (my pick; change with `--data_args`).
- Data: `sensors.csv` (4000 rows, no NaNs). Time split 70/15/15, per-sensor standardisation from train stats.
- Hardware/strategy: DDP, bf16 (the model is 0.27M params; FSDP2 is supported via `--strategy fsdp` and passed its 2-process check).
- W&B: level `full`, project `sensor-forecast`, entity unset, mode online by default (`--wandb_mode offline` used here).
- Flash attention on (`--use_flash_attention true`), fixed conventions as in the skill.

## Reply to user
Project: /home/claude/ml-distributed-training-workspace/iteration-2/sensor-forecast-vague-request/with_skill/outputs/

Built:
- Model (`model.py`): native patch-transformer forecaster (0.265M params) that predicts the next 24 steps of all 6 sensors as the last value plus a learned residual, so it starts at the naive baseline.
- Data (`data.py`): sliding windows over sensors.csv, time-based split (last 15% held out, never touched), W&B tables with context/truth/forecast plots per sensor and per-sensor MAE. `--data_args '{"synthetic": true}'` gives a fallback series.
- Logging: full level, i.e. loss/MAE/RMSE/per-sensor MAE, naive-baseline MAE and skill score, lr, grad norms, per-layer weight/grad/update norms, histograms, activations, model graph, system stats, throughput, per-rank stats, checkpoint artifacts, forecast plots.

Commands (from the project dir):
- Tests: `python smoke_test.py && python smoke_test.py --dist-check && python check_conventions.py`
- Train on all GPUs of one node: `NPROC=<gpus> ./launch.sh --run_name sensors-v1`
- Multi-node: `NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<ip> ./launch.sh`
- Resume: re-run the same command (auto).
- Offline logging: add `--wandb_mode offline`, later `wandb sync runs/<name>/wandb/offline-run-*`. Online needs `wandb login`.

Results: smoke test 7/7 and 8/8 with the distributed check (DDP and FSDP), convention checker 0 violations. Short 2-process run: eval MAE (standardised units) went 0.198 (step 30) -> 0.147 (60) -> 0.141 (90, after resume from step 60), against 0.869 for the last-value baseline. Eval, checkpoints and resume all worked.

Not verified here: GPU/NCCL speed, flash kernels on CUDA (CPU only here; flash and reference attention agree on CPU), online W&B upload. The 90-step run is a test, not a trained model; run the full 3000 steps. Possible follow-ups: check the horizon/context suit your use case, and evaluate on the untouched last 15%.

## Terminal output (produced in this directory)
```
## smoke_test.py
PASS  1. model builds, params finite  -> 0.265M params
PASS  2. data: batch loads  -> {'x': '(8, 96, 6) torch.float32', 'y': '(8, 24, 6) torch.float32', 'start': '(8,) torch.int64'}
PASS  3. forward pass  -> loss=1.0140
PASS  4. backward pass (all params get finite grads)  -> grad_norm=4.2482
PASS  5. overfit one batch (<= 300 steps)  -> loss 1.0140 -> 0.1008 in 10 steps
PASS  6. attention: flash == reference  -> 3 attention layers, max |diff|=2.38e-07 (tolerance 1e-04)
PASS  7. mixed precision forward/backward  -> bf16 ok, loss=1.0140

7/7 checks passed

## smoke_test.py --dist-check (ddp)
PASS  1. model builds, params finite  -> 0.265M params
PASS  2. data: batch loads  -> {'x': '(8, 96, 6) torch.float32', 'y': '(8, 24, 6) torch.float32', 'start': '(8,) torch.int64'}
PASS  3. forward pass  -> loss=1.0140
PASS  4. backward pass (all params get finite grads)  -> grad_norm=4.2482
PASS  5. overfit one batch (<= 300 steps)  -> loss 1.0140 -> 0.1008 in 10 steps
PASS  6. attention: flash == reference  -> 3 attention layers, max |diff|=2.38e-07 (tolerance 1e-04)
PASS  7. mixed precision forward/backward  -> bf16 ok, loss=1.0140
[W1125 09:26:45.856263499 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:45375 (errno: 97 - Address family not supported by protocol).
[W1125 09:26:45.971718214 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:45375 (errno: 97 - Address family not supported by protocol).
PASS  8. distributed (ddp) 2-process check  -> 2 procs, gloo/cpu, strategy=ddp: wrap + fwd/bwd + 2 SGD steps, params in sync

8/8 checks passed

## smoke_test.py --strategy fsdp --dist-check
PASS  8. distributed (fsdp) 2-process check  -> 2 procs, gloo/cpu, strategy=fsdp: wrap + fwd/bwd + 2 SGD steps, params in sync

## check_conventions.py
0 convention violation(s)

## training run 1 (60 steps, 2 procs)
W1125 09:27:17.907000 517 dist-packages/torch/distributed/run.py:982] 
W1125 09:27:17.907000 517 dist-packages/torch/distributed/run.py:982] *****************************************
W1125 09:27:17.907000 517 dist-packages/torch/distributed/run.py:982] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W1125 09:27:17.907000 517 dist-packages/torch/distributed/run.py:982] *****************************************
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in runs/short/wandb/offline-run-20261125_092720-52ammwor
wandb: View this run in the terminal with `wandb leet`
wandb: WARNING Symlinked 1 file into the W&B run directory; call wandb.save again to sync new files.
wandb: logging graph, to disable use `wandb.watch(log_graph=False)`
world=2 device=cpu strategy=ddp flash=True global_batch=64 steps=60
[eval] step 30: loss=0.0635 mae=0.1980 mae_s0=0.2451 mae_s1=0.2405 mae_s2=0.2201 mae_s3=0.1901 mae_s4=0.1529 mae_s5=0.1393 naive_mae=0.8694 rmse=0.2515 skill=0.9466
wandb: Adding directory to artifact (runs/short/checkpoints/step_000000030)... Done. 0.0s
[eval] step 60: loss=0.0359 mae=0.1471 mae_s0=0.1967 mae_s1=0.1757 mae_s2=0.1542 mae_s3=0.1384 mae_s4=0.1142 mae_s5=0.1034 naive_mae=0.8694 rmse=0.1894 skill=0.9698
wandb: Adding directory to artifact (runs/short/checkpoints/step_000000060)... Done. 0.0s
wandb: 
wandb: Run history:
wandb:                          +243 ...
wandb: 
wandb: Run summary:

## training run 2 (resume to 90)
wandb: Tracking run with wandb version 0.31.2
wandb: View this run in the terminal with `wandb leet`
wandb: WARNING Symlinked 1 file into the W&B run directory; call wandb.save again to sync new files.
wandb: logging graph, to disable use `wandb.watch(log_graph=False)`
[resume] runs/short/checkpoints/step_000000060 @ step 60
world=2 device=cpu strategy=ddp flash=True global_batch=64 steps=90
[eval] step 90: loss=0.0331 mae=0.1412 mae_s0=0.1883 mae_s1=0.1722 mae_s2=0.1468 mae_s3=0.1324 mae_s4=0.1096 mae_s5=0.0979 naive_mae=0.8694 rmse=0.1817 skill=0.9722
wandb: Adding directory to artifact (runs/short/checkpoints/step_000000090)... Done. 0.0s
wandb:                          +243 ...
wandb: act_absmax/blocks.0.attn.proj 1.00781
wandb:  act_absmax/blocks.0.attn.qkv 2.34375
wandb:     act_absmax/blocks.0.mlp.0 2.48438
```
