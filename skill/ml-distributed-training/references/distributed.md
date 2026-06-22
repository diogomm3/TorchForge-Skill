# Distributed PyTorch: choices and pitfalls

## DDP vs FSDP2 - how to choose (ask or infer from model size and GPU memory)
- **DDP** (default): every GPU holds the full model + optimizer + grads. Use when
  `params * ~16 bytes` (fp32 weights + Adam states + grads, less with bf16) fits in one GPU with room for
  activations: roughly up to 1-2B params on 80 GB. Simplest, fastest at that scale, supports fp16 GradScaler.
- **FSDP2** (`--strategy fsdp`, `fully_shard`): shards params/grads/optimizer states across ranks, all-gathers one
  block at a time. Use when the model does not fit with DDP, or to buy larger batches. Needs `fsdp_units()` on
  the model (list of repeated blocks) to get real memory savings. bf16/fp32 only in this template.
- Single GPU: just `python train.py` - same code path, no process group.
- Multi-node: `NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<ip> ./launch.sh`. Same strategy flags.
- Tensor/pipeline parallelism is out of scope for the template; if the user needs it, say so and propose
  `torch.distributed.tensor.parallel` / `torchtitan` rather than bending this template.

## Batch-size arithmetic
`global_batch = batch_size (per GPU) x grad_accum x world_size`. The LR was tuned for some global batch; if
the user changes world size, scale LR (linear for SGD/small batches, ~sqrt for Adam) and say so.
Gradient accumulation skips the all-reduce on non-final micro-steps (`no_sync` / `set_requires_gradient_sync`).

## Things that bite
1. **Unused parameters (DDP)**: a parameter that gets no gradient makes DDP error or hang. The smoke test lists
   them. Fix the model (preferred), or `--find_unused_parameters true` (slower).
2. **Rank-divergent control flow**: any collective (all-reduce, FSDP forward, `param_stats`) inside an `if rank == 0`
   deadlocks. Compute on all ranks, *log* on rank 0.
3. **Uneven data per rank**: `DistributedSampler(drop_last=True)` for train guarantees equal step counts. Validation
   pads (duplicates a few samples) so every rank runs the same number of batches; the bias is negligible
   but mention it if the val set is tiny.
4. **Seeds**: same seed everywhere => identical init; `DistributedSampler(seed=...)` + `set_epoch` gives a different
   shuffle per epoch, identical across ranks (each takes its slice). Don't add the rank to the model seed.
5. **BatchNorm**: per-GPU statistics; use `SyncBatchNorm` for small per-GPU batches.
6. **Checkpointing**: uses `torch.distributed.checkpoint` (DCP) - every rank must call `save_checkpoint`; the same
   directory loads under DDP, FSDP, or a different world size (re-sharding is automatic). `COMPLETE` is written last,
   so a crash mid-save never gets resumed from. `final_model.pt` is a consolidated plain state dict.
7. **Resume granularity**: model/optimizer/scheduler/scaler/step are exact. The data position is restored by
   fast-forwarding the sampler within the epoch, which re-reads skipped batches (cheap for in-memory data, slow
   for heavy decode pipelines - mention it).
8. **Pre-emption**: SIGTERM is caught; the loop checkpoints at the next log boundary and exits cleanly (re-run the
   same command to resume).
9. **`torch.compile`**: speeds up steady state, but disable it while debugging, and when `log_activations` is on
   (hooks cause graph breaks/recompiles on hist steps).
10. **NCCL hangs**: `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` (set in launch.sh) turns hangs into errors. For debugging use
    `NCCL_DEBUG=INFO` and `TORCH_DISTRIBUTED_DEBUG=DETAIL`.
11. **CPU testing**: with no GPU the code uses gloo on CPU, so `torchrun --nproc_per_node=2 train.py` and the smoke
    test's `--dist-check` validate the distributed logic anywhere (it does not validate NCCL/GPU-specific behaviour or speed).

## Large-model initialisation (FSDP, model too big to materialise on one GPU)
Build under `torch.device("meta")`, `fully_shard`, then `model.to_empty(device=...)` and run the init function (or
load a checkpoint with `set_model_state_dict(..., StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))`).
Only do this when the user's model needs it; the default path builds on the target device.

## World size 1 and resume exactness

- `python train.py` (no launcher) is rank 0 of 1: no process group is created, DDP is skipped, collectives are no-ops.
  `torchrun --nproc_per_node=1` and FSDP2 with a one-device mesh also work. Test that path, because many users have one GPU.
- Resume is exact for the same world size and strategy: checkpoints store per-rank RNG state, the position inside the
  epoch (`micro`) and the scheduler/scaler. `resume_test.py` compares an uninterrupted run with stop + resume
  (bit-identical weights, equal losses) for 1 process, 2-process DDP and 2-process FSDP. Changing world size on resume
  works but cannot be bit-identical (different sharding of the data and RNG).
- tqdm bars exist only on rank 0 (`progress.make_bar`), so multi-rank output stays readable.
