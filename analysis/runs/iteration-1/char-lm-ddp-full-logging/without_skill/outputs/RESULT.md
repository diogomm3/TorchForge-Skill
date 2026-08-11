# Char-level GPT, DDP, full W&B logging

## Choices I made (you weren't available to ask)
- Model: GPT-style decoder, 6 layers / 6 heads / 384 dim / block 256 (~10.7M params with weight tying), dropout 0.1, pre-LN, SDPA causal attention. Default config is sized for 4xA100; CLI flags change it.
- Data: input.txt is character-tokenized (vocab 29), 90/10 train/val split, random-crop batches, a different data stream per rank.
- Launch: `torchrun --standalone --nproc_per_node=4 train.py` (NCCL, bf16 autocast on CUDA). Per-GPU batch 64, so global batch 256 sequences. AdamW, cosine LR with warmup, grad clip 1.0, 5000 steps by default.
- W&B: project `charlm-test`, rank 0 only. Logged: loss, val loss/ppl, LR, tokens seen, pre-clip grad norm; per-parameter weight and gradient norms plus histograms (every `--hist_every`); activation mean/std/absmax per block/attn/mlp, with histograms per block; generated samples (Table and HTML) every `--sample_every`. Gradients are logged after DDP all-reduce and before clipping.
- Sandbox: no GPU, so tests ran on CPU/gloo with 2 processes and `WANDB_MODE=offline`. The NCCL/A100 path (bf16, `device_ids`) is written but NOT executed here.
- Real run: use online W&B (`wandb login`, no WANDB_MODE).

## Bugs found and fixed while testing
- `rec.active = ...` ran on every rank but `rec` only exists on rank 0, so the non-master ranks would have hit a NameError.
- `ReduceOp.AVG` is NCCL-only, so I replaced it with SUM then divide by world size, which works on any backend.

## Files
model.py, data.py, wandb_logging.py, train.py, test_forward_backward.py, input.txt, plus artifacts from the test run (wandb/ offline run, ckpt/).

## Before the big launch
1. `python test_forward_backward.py` (single process), and `torchrun --standalone --nproc_per_node=4 test_forward_backward.py` on the real box (that script uses gloo/CPU).
2. Run a short smoke run on the GPUs: `torchrun --standalone --nproc_per_node=4 train.py --max_steps 50`.
3. Histograms cost time (many `.item()` syncs). If needed, raise `--hist_every` or `--log_every`.
Note: the DDP sync check in the test is weak, because DDP broadcasts rank 0's weights at construction. It confirms ranks agree after optimizer steps, which is what matters.

## Forward/backward test output (verbatim)
```
$ python test_forward_backward.py
W1124 00:52:52.979000 498 dist-packages/torch/distributed/run.py:982] 
W1124 00:52:52.979000 498 dist-packages/torch/distributed/run.py:982] *****************************************
W1124 00:52:52.979000 498 dist-packages/torch/distributed/run.py:982] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, to avoid your system being overloaded, please further tune the variable for optimal performance in your application as needed. 
W1124 00:52:52.979000 498 dist-packages/torch/distributed/run.py:982] *****************************************
[W1124 00:52:52.329315794 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:44087 (errno: 97 - Address family not supported by protocol).
[W1124 00:52:53.515704190 socket.cpp:764] [c10d] The client socket cannot be initialized to connect to [localhost]:46615 (errno: 97 - Address family not supported by protocol).

```

## Short training run (verbatim, 2 CPU ranks, 40 steps, tiny model)
```
$ WANDB_MODE=offline torchrun --standalone --nproc_per_node=2 train.py --device cpu --n_layer 2 --n_head 2 --n_embd 64 --block_size 64 --batch_size 16 --max_steps 40 --warmup 5 --log_every 5 --hist_every 10 --eval_every 20 --eval_iters 3 --sample_every 20 --sample_len 80 --ckpt_every 20 --run_name smoke
(torchrun/gloo socket warnings filtered)
wandb: Tracking run with wandb version 0.31.2
wandb: W&B syncing is set to `offline` in this directory. Run `wandb online` or set WANDB_MODE=online to enable cloud syncing.
wandb: Run data is saved locally in /home/claude/ml-distributed-training-workspace/iteration-1/char-lm-ddp-full-logging/without_skill/outputs/wandb/offline-run-20261124_005235-41g05gux
wandb: View this run in the terminal with `wandb leet`
params=0.11M vocab=29 world=2 device=cpu bf16=False
step     0 loss 3.4038 gnorm 2.271 lr 2.00e-04
  eval step 0: train 3.3591 val 3.3602
  sample@0: 'TT ogseaitptkteAeeTAA AMhrbeldannv.waMmgoylcys.yacMt\n\nq. ...wuukklt.edatggu.bppec'
step     5 loss 3.0856 gnorm 1.072 lr 1.00e-03
step    10 loss 2.9029 gnorm 1.622 lr 9.55e-04
step    15 loss 2.7488 gnorm 1.139 lr 8.31e-04
step    20 loss 2.6535 gnorm 0.953 lr 6.50e-04
  eval step 20: train 2.6090 val 2.6219
  sample@20: 'Tle n hti.mlkd htaaatiintthelsahhcans th wrd b thihd.Tind.Mwnoyol...uthe  we fig '
step    25 loss 2.5930 gnorm 0.898 lr 4.50e-04
step    30 loss 2.5524 gnorm 0.787 lr 2.69e-04
step    35 loss 2.5114 gnorm 0.783 lr 1.45e-04
  eval step 39: train 2.4887 val 2.4940
  sample@39: 'Ta aeia bt beave teirasigalte.llAd be re p li a s itlliatwd s r ranogd fheran t w'
wandb: 
wandb: Run history:
wandb: act/blocks.0.attn/absmax ▁█▇▅
wandb:   act/blocks.0.attn/mean ▅█▆▁
wandb:    act/blocks.0.attn/std ▁█▄▃
wandb:  act/blocks.0.mlp/absmax ▁▆██
wandb:    act/blocks.0.mlp/mean ▅▁█▄
wandb:     act/blocks.0.mlp/std ▁▄▇█
wandb:      act/blocks.0/absmax ▁▄▇█
wandb:        act/blocks.0/mean ▃▁█▁
wandb:         act/blocks.0/std ▁▄▇█
wandb: act/blocks.1.attn/absmax ▁▅▆█
wandb:                      +81 ...
wandb: 
wandb: Run summary:
wandb: act/blocks.0.attn/absmax 0.0735
wandb:   act/blocks.0.attn/mean 2e-05
wandb:    act/blocks.0.attn/std 0.00558
wandb:  act/blocks.0.mlp/absmax 0.25807
wandb:    act/blocks.0.mlp/mean -0.0
wandb:     act/blocks.0.mlp/std 0.07869
wandb:      act/blocks.0/absmax 0.31807
wandb:        act/blocks.0/mean -0.00021
wandb:         act/blocks.0/std 0.08617
wandb: act/blocks.1.attn/absmax 0.08639
wandb:                      +81 ...
wandb: 
wandb: You can sync this run to the cloud by running:
wandb: wandb sync /home/claude/ml-distributed-training-workspace/iteration-1/char-lm-ddp-full-logging/without_skill/outputs/wandb/offline-run-20261124_005235-41g05gux
wandb: Find logs at: ./wandb/offline-run-20261124_005235-41g05gux/logs
```
Loss fell from 3.40 to 2.51 in 40 steps and val loss tracked train loss, so there is no sign of a bug. The run is far too short to say anything about model quality.
