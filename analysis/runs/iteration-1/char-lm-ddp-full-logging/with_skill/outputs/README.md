# charlm: GPT-style character-level LM, DDP + W&B (project `charlm-test`)

Model: 6-layer, d=256, 8-head pre-LN GPT (4.8M params), ctx 256, tied embeddings. Data: `input.txt`, char vocab, last 10% = val.

```bash
pip install -r requirements.txt
python smoke_test.py --bs 4 --steps 120 --batch_size 4          # fwd/bwd/overfit/amp
python smoke_test.py --dist-check --bs 4 --steps 120 --batch_size 4   # 2-proc CPU DDP check
wandb login                                                     # or export WANDB_API_KEY
NPROC=4 ./launch.sh                                             # 4xA100 DDP, full W&B logging, 5000 steps
NPROC=4 ./launch.sh --max_steps 20000 --batch_size 128          # scale up
./launch.sh --wandb_mode offline ...; wandb sync runs/charlm/wandb/offline-run-*   # air-gapped
```
Resume is automatic: rerun the same command (`--resume auto`). Every knob is a flag in `config.py`.
