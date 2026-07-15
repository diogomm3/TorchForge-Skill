#!/usr/bin/env bash
# Usage:
#   ./launch.sh                       # all visible GPUs on this node (or 1 CPU process)
#   NPROC=4 ./launch.sh --strategy fsdp --max_steps 20000
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 ./launch.sh      # run on each node with its own NODE_RANK
# Extra args are forwarded to train.py (see config.py for every flag).
set -euo pipefail
NPROC=${NPROC:-$(python -c "import torch;print(max(1,torch.cuda.device_count()))")}
NNODES=${NNODES:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1          # fail fast instead of hanging on a dead rank
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# export WANDB_API_KEY=...   (or run `wandb login` once). For air-gapped nodes: --wandb_mode offline, then `wandb sync runs/<name>/wandb/offline-run-*`

if [ "$NNODES" -gt 1 ]; then
  exec torchrun --nnodes="$NNODES" --node_rank="${NODE_RANK:?set NODE_RANK}" --nproc_per_node="$NPROC" \
       --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR:?set MASTER_ADDR}:${MASTER_PORT:-29500}" train.py "$@"
else
  exec torchrun --standalone --nproc_per_node="$NPROC" train.py "$@"
fi
