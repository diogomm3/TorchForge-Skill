# char-LM DDP full-logging run (iteration 2)

- Conventions: `python check_conventions.py` -> 0 convention violation(s).
- Smoke: 8/8 (overfit 4.20 -> 1.01, flash == reference 6e-8, bf16, DDP dist-check).
- Short 2-process DDP run (ctx=64, 20 steps, eval/save every 10, W&B offline,
  full logging): completed (logs/train_fix1.txt).
- Resume: re-launched to 30 steps, resumed from checkpoint (logs/train_fix2.txt).
- Initial crash: generate_samples let the sequence outgrow ctx (32 prompt + 64
  new > ctx 64) -> positional-embedding IndexError. Fixed by cropping to the
  context window in data.py; logs/train1.txt, train2.txt are the failed runs.
