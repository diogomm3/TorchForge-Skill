# RESULT

## Choices I made (you were not available to ask)
- Task: multivariate forecasting; predict the next 24 steps of all 6 sensors from the previous 96 steps (direct multi-horizon). The CSV has 4000 rows and a `timestamp` column, which is dropped; rows are treated as evenly spaced.
- Split is chronological 70/15/15 (2800/600/600 rows). Normalisation uses train statistics only. Windows never cross split boundaries for targets.
- Model: small pre-norm Transformer encoder (83k params) with a last-value residual, so it starts at the persistence baseline. The baseline is also reported everywhere, so "skill vs persistence" shows whether the model learns anything.
- Multi-GPU: DDP via `torchrun`, NCCL on GPU and gloo on CPU. Per-GPU batch 64, LR scaled by sqrt(global_batch/256), warmup then cosine decay, grad clipping, bf16 autocast on CUDA, early stopping, best/last checkpoints, `--resume`.
- Metrics are all-reduced across ranks. Only rank 0 logs to W&B and saves checkpoints.
- W&B logging: full config, dataset stats table, train loss/LR/grad-norm (pre-clip)/clip flag/throughput/data-wait fraction/GPU memory, weight and gradient histograms, per-epoch val MSE/MAE/RMSE in original units, persistence MSE, skill, per-sensor and per-horizon curves, forecast plots, test table, model artifact, and a NaN alert.
- Caveat: DistributedSampler pads eval sets to equalise ranks, so counts can be off by up to world-1 windows (seen: 578 vs 577). This effect is negligible.
- I could not test on real GPUs (none here). I ran 2 CPU processes with gloo instead, so NCCL and CUDA paths (bf16, memory metrics) are unexercised. W&B ran in offline mode; sync with `wandb sync`.
- A bug found in the short run was fixed: `torch.load` needs `weights_only=False` for my own checkpoints, which contain numpy arrays.

## Usage
```
pip install -r requirements.txt
python test_forward_backward.py
torchrun --standalone --nproc_per_node=NUM_GPUS train.py --csv sensors.csv --project sensor-forecast
```

## Final reply
I built the project in this directory. It forecasts the next 24 steps of your 6 sensors from the previous 96, using a small Transformer, and trains with DDP across all GPUs (`torchrun --standalone --nproc_per_node=N train.py --csv sensors.csv`). W&B logging is extensive, as listed above. I tested it on CPU only, with 2 gloo processes, because there is no GPU here. The forward/backward test passed. The 60-step distributed run beat the "repeat the last value" baseline: test MSE 0.908 against 1.187 for persistence in normalised units (skill +0.235). That run was far too short to judge final quality. Defaults (window 96, horizon 24, 70/15/15 split) are guesses, so change `--context`, `--horizon` and the split flags to suit your data.

## Verbatim: forward/backward test (python test_forward_backward.py)
```
sensors: ['sensor_0', 'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5'] rows: 4000 splits: (0, 2800) (2800, 3400) (3400, 4000)
windows: 2681 577 577
/home/claude/ml-distributed-training-workspace/iteration-1/sensor-forecast-vague-request/without_skill/outputs/forecast/model.py:16: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.enc = nn.TransformerEncoder(enc, layers)
params: 83024
forward ok (8, 24, 6), loss=1.4621, all 31 params have finite grads
overfit one batch: 1.4714 -> 0.0278
ALL TESTS PASSED
```

## Verbatim: short training run (torchrun --standalone --nproc_per_node=2 train.py --csv sensors.csv --epochs 3 --max_steps 60 --batch_size 32 --warmup_steps 10 --log_every 5 --hist_every 20 --run_name smoke, WANDB_MODE=offline)
```
W1124 00:52:54.816000 507 dist-packages/torch/distributed/run.py:982] 
W1124 00:52:54.816000 507 dist-packages/torch/distributed/run.py:982] *****************************************
W1124 00:52:54.816000 507 dist-packages/torch/distributed/run.py:982] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W1124 00:52:54.816000 507 dist-packages/torch/distributed/run.py:982] *****************************************
[W1124 00:52:54.154279927 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:34661 (errno: 97 - Address family not supported by protocol).
[W1124 00:52:54.233682125 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:35901 (errno: 97 - Address family not supported by protocol).
[W1124 00:52:59.095334926 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:35901 (errno: 97 - Address family not supported by protocol).
[W1124 00:52:59.159477997 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:35901 (errno: 97 - Address family not supported by protocol).
/home/claude/ml-distributed-training-workspace/iteration-1/sensor-forecast-vague-request/without_skill/outputs/forecast/model.py:16: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.enc = nn.TransformerEncoder(enc, layers)
/home/claude/ml-distributed-training-workspace/iteration-1/sensor-forecast-vague-request/without_skill/outputs/forecast/model.py:16: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.enc = nn.TransformerEncoder(enc, layers)
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in /home/claude/ml-distributed-training-workspace/iteration-1/sensor-forecast-vague-request/without_skill/outputs/wandb_logs/wandb/offline-run-20261124_005304-nejvgfiz
wandb: View this run in the terminal with `wandb leet`
[rank0] world=2 device=cpu params=83,024 train/val/test windows=2681/577/577 global_bs=64 lr=5.00e-04 steps/epoch=41
[epoch 0] step=41 train_loss=1.2180 val_mse=0.9592 persistence_mse=1.1946 skill=+0.197 best=0.9592 (10.8s)
[epoch 1] step=60 train_loss=0.9603 val_mse=0.9271 persistence_mse=1.1946 skill=+0.224 best=0.9271 (5.7s)
stopping: max_steps at step 60
[test] mse=0.9076 mae=0.7681 persistence_mse=1.1865 skill=+0.235 rmse_orig_units=1.1870
wandb: 
wandb: Run history:
wandb:                        epoch ▁▁▂▂▃▃▄▄▄▄▄▅▅▆▆██
wandb:                  global_step ▁▁▂▃▃▄▄▅▆▆▆▇▇██
wandb:                grads/clipped ▁▁▁▁▁▁▁▁▁▁▁▁▁
wandb:    grads/global_norm_preclip █▇▅▃▂▂▂▁▂▁▂▁▁
wandb:           sys/data_wait_frac █▃▂█▆▅▄▃▃▂▁▁▁
wandb:              sys/elapsed_min ▁▁▂▂▃▃▄▄▅▆▇▇█
wandb:      sys/step_time_compute_s ▁▁▁▃▃▄▄▅▅██▆▇
wandb:                   train/loss █▆▅▄▅▄▂▂▂▁▁▁▁
wandb:                     train/lr ▂▄██▇▇▆▅▄▃▂▁▁
wandb: train/samples_per_sec_global ███▆▅▅▄▄▃▁▁▂▁
wandb:                          +21 ...
wandb: 
wandb: Run summary:
wandb:                     epoch 2
wandb:               global_step 60
wandb:             grads/clipped 0
wandb: grads/global_norm_preclip 0.35911
wandb:                  n_params 83024
wandb:        sys/data_wait_frac 0.00114
wandb:           sys/elapsed_min 0.29066
wandb:   sys/step_time_compute_s 0.27345
wandb:         test/baseline_mse 1.18646
wandb:                  test/mae 0.76809
wandb:                       +28 ...
wandb: 
wandb: You can sync this run to the cloud by running:
wandb: wandb sync /home/claude/ml-distributed-training-workspace/iteration-1/sensor-forecast-vague-request/without_skill/outputs/wandb_logs/wandb/offline-run-20261124_005304-nejvgfiz
wandb: Find logs at: ./wandb_logs/wandb/offline-run-20261124_005304-nejvgfiz/logs
```
