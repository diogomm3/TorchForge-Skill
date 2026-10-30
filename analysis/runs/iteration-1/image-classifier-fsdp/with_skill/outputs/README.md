# shapes ViT + FSDP2
Data: data/images/<class>/*.png (3 classes, 32x32). Model: small hand-written ViT (model.py). Defaults: FSDP2, W&B project `shapes`, offline, level full.
- Smoke test: `python smoke_test.py && python smoke_test.py --strategy fsdp --dist-check`
- Train (2 procs): `torchrun --standalone --nproc_per_node=2 train.py --run_name shapes1`
- Single node GPUs: `./launch.sh`; resume: re-run the same command (resume=auto)
- Scale up: `--model_args '{"dim":768,"depth":12,"heads":12,"patch":4,"num_classes":3}'`
- Sync offline runs: `wandb sync runs/<run_name>/wandb/offline-run-*`
