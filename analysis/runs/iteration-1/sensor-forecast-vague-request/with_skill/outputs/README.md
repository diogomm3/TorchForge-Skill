# Sensor forecaster (GRU, DDP, W&B full logging)

Forecasts the next 24 steps of all 6 sensors in `sensors.csv` from the previous 96 (standardised, time-split 85/15).

    pip install -r requirements.txt
    python smoke_test.py && python smoke_test.py --dist-check          # forward/backward + 2-proc check
    ./launch.sh                                                         # all GPUs on this node (torchrun, DDP)
    torchrun --standalone --nproc_per_node=2 train.py --max_steps 60 --eval_every 30 --save_every 30 --num_workers 0 --wandb_mode offline
    # resume: re-run the same command (resume=auto); multi-node: see launch.sh
    wandb sync runs/<run_name>/wandb/offline-run-*                      # upload an offline run
    # knobs: --data_args '{"context":192,"horizon":48,"csv":"sensors.csv"}' --model_args '{"hidden":256,"layers":3}'
