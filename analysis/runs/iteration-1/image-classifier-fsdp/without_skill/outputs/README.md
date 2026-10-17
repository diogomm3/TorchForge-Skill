# shapes: FSDP2 image classifier
    torchrun --nproc_per_node=N test_forward_backward.py
    WANDB_MODE=offline torchrun --nproc_per_node=N train.py --model vit|cnn [--bf16] ...
    wandb sync runs/<run>/wandb/offline-run-*     # when online
Files: shapes/data.py, shapes/model.py, shapes/dist.py (FSDP2 sharding), train.py, test_forward_backward.py.
