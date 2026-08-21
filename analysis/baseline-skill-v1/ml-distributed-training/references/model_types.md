# Model-type playbook

Read the section for the model type the user chose. Each section gives: how to fill the
`model.py` / `data.py` contract, the right loss/metrics, what `log_samples` should show,
and the gotchas that most often bite. Table of contents:

1. Image classification
2. Language model (decoder-only, next-token)
3. Text classification / encoder (fine-tuning)
4. Seq2seq (translation, summarisation)
5. Segmentation / detection-style dense prediction
6. Generative: VAE / diffusion
7. Tabular / MLP regression or classification
8. Time-series forecasting
9. Custom architecture
10. Large streaming datasets
11. Fine-tuning a pretrained model

General rules for all of them (details and rationale in `conventions.md`):
- forward takes the batch dict as kwargs and returns `{"loss", "metrics": {...}, ...}`; keep the loss inside forward.
- **Every model is written natively with `torch`.** Never import ResNet/ViT/UNet/BERT/etc. from torchvision, timm,
  monai, transformers or any other library. You may read their source to see how a reference implementation is
  built, then re-implement it in `model.py` (note "structure follows <library>'s <file>" in the docstring).
- **Every attention layer is `attention.Attention`** built with `use_flash=cfg.use_flash_attention`.

---

## 1. Image classification
- **Model**: a ResNet or ViT written natively in `model.py` (read torchvision's `resnet.py` / `vision_transformer.py`
  for reference, do not import them). Config knobs via `model_args`: `{"arch": "resnet18", "num_classes": 10}`.
- **Data**: a native `Dataset` over an `<class>/<file>` folder layout reading files with PIL; return
  `{"image": CxHxW float, "label": long}`. Write the transforms with tensor ops (no torchvision.transforms).
  Normalise inside the dataset. Augment only the train split (random crop/flip).
  Use a different augmentation RNG per worker/rank (DataLoader handles worker seeding; the
  sampler handles rank sharding).
- **Loss/metrics**: cross-entropy (+ `label_smoothing` optional); metrics `acc`, `top5`.
- **log_samples**: `wandb.Table` with `wandb.Image(img_denormalised)`, true label name, predicted
  label name, confidence, and the top-3 probabilities. Show the *denormalised* image or the
  samples look like noise. At step 0 (outputs=None) log raw augmented inputs: this catches
  broken augmentation/label alignment immediately.
- **Gotchas**: BatchNorm under DDP -> use `nn.SyncBatchNorm` (or GroupNorm) if per-GPU
  batch < 16; channels_last + bf16 is a free speedup on GPU; FSDP2 shards best per residual stage
  (`fsdp_units()` returns the stages).

## 2. Language model (decoder-only)
- **Model**: GPT-style (`nn.Embedding`, N x [RMSNorm/LayerNorm, causal
  `attention.Attention(causal=True, use_flash=cfg.use_flash_attention)`, MLP], tied output head). `fsdp_units()` returns
  `self.blocks`. Config: `{"vocab": 50304, "d_model": 768, "n_layer": 12, "n_head": 12, "ctx": 1024}`.
  Pad vocab to a multiple of 64 for tensor-core efficiency.
- **Data**: pre-tokenise once to a `uint16/uint32` `np.memmap` (`train.bin`, `val.bin`) and sample
  fixed-length windows: item = `{"input_ids": x[i:i+ctx], "labels": x[i+1:i+ctx+1]}`. A map-style
  dataset over the memmap works with DistributedSampler and needs no streaming machinery.
  Tokenizer: native only. Use a character/byte-level vocabulary, or write a small BPE in the project; an external
  tokenizer library needs the user's explicit approval (state it in the README).
- **Loss/metrics**: cross-entropy over tokens (`ignore_index=-100` for padding); metrics `ppl = exp(loss)`
  (compute from eval-mean loss, not a mean of per-batch ppl), token accuracy.
- **perf**: samples/s understates LM speed; add `tokens_per_s` (= samples/s x ctx) to your notes.
- **Samples**: implement BOTH hooks in `data.py`. `log_samples` -> table of decoded input | target | argmax
  prediction (also at step 0 with `outputs=None`, to verify tokenisation and the offset-by-one labels).
  `generate_samples(model, batch, n, device)` -> table of `prompt | sampled continuation | true continuation`
  (~32-64 new tokens, 8 prompts, temperature 0.8, loop calling ONLY `model(input_ids=x)["logits"]`, never
  `model.generate`, so it works through DDP/FSDP wrappers). Teacher-forced argmax alone is NOT enough for an LM:
  it hides whether free-running generation works.
  **Crop the running context to the last `ctx` tokens before every forward call** (`x = seq[:, -ctx:]`): position
  embeddings and any fixed-size buffers have `ctx` entries, and a loop that lets the sequence grow past it crashes
  with `IndexError: index out of range in self` (this killed a real run once, mid-training, at the first
  evaluation). `smoke_test.py` check 7 runs both sample hooks so this is caught before training. If the model needs a KV-cache for speed, add it inside forward.
- **Gotchas**: init scale (std 0.02, residual projections scaled by 1/sqrt(2*n_layer)) - the overfit
  test will show if init is off; no weight decay on embeddings/norms (train.py already excludes
  all params with ndim < 2; also exclude embeddings if you want exact GPT behaviour); expected
  init loss is ~ln(vocab) (e.g. 10.8 for 50k) - if not, labels are misaligned.

## 3. Text classification / encoder fine-tuning
- **Model**: a native transformer encoder (non-causal `attention.Attention`) + pooled head. Forward takes
  `input_ids, labels` and returns the dict. Padding masks are not supported by the flash path: pack/bucket
  sequences to equal length, or set `use_flash_attention=false` and pass `attn_mask`.
- **Data**: native tokenisation -> `collate_fn` (pad to batch max, not global max) exposed at module level in
  `data.py`.
- **Metrics**: acc, macro-F1 (accumulate counts, not per-batch F1; or log acc only inside the loop and
  compute F1 in `log_samples`/post-eval).
- **log_samples**: text | label | pred | confidence; sort misclassified examples first.

## 4. Seq2seq
- **Model**: native encoder-decoder transformer (decoder cross-attention is
  `attention.Attention(cross=True, ...)` called as `attn(x, context=encoder_out)`). Forward takes `src_ids, src_mask, tgt_in, tgt_out`.
- **Loss**: cross-entropy with `ignore_index` pad; label smoothing 0.1 is standard.
- **Samples**: `generate_samples` (see section 2 for the contract) -> source | reference | greedy output. BLEU/ROUGE implemented natively (a short n-gram
  counter) on a fixed 256-example subset at eval time and logged as a scalar.
- **Gotchas**: teacher forcing shift; length-bucketed batching reduces padding waste.

## 5. Segmentation / dense prediction
- **Model**: U-Net / DeepLab / SegFormer head. Loss: CE (+ Dice). Metrics: mIoU (accumulate a confusion
  matrix across the eval set - sum it with all_reduce; do not average per-batch IoU).
- **log_samples**: `wandb.Image(img, masks={"prediction": {...}, "ground_truth": {...}}, )` with
  `class_labels`; W&B renders the overlay with a toggle - far better than side-by-side PNGs.
- **Gotchas**: resize masks with nearest-neighbour; ignore_index=255 for unlabeled pixels.

## 6. Generative: VAE / diffusion
- **VAE**: loss = recon + beta*KL, log both separately in `metrics`; log `beta` schedule. Samples: grid of
  reconstructions and of decoding `z ~ N(0, I)`.
- **Diffusion (DDPM-style)**: model predicts noise; forward samples `t` and noise internally so the loss is
  inside forward. Use EMA of weights (keep an EMA copy and swap in for sampling; with FSDP keep EMA
  sharded too, or sample from the non-EMA model first). Samples: fixed-seed generation grid every
  `sample_every` steps using the SAME noise each time so progress is visible; also log the noise-level
  loss breakdown (`loss_t_low`, `loss_t_high`).
- **Gotchas**: loss is a poor progress signal - samples are the real metric, so lean on `sample_every`;
  bf16 is fine, fp16 is not for most diffusion nets.

## 7. Tabular / MLP
- **Data**: CSV/parquet -> standardise numeric columns with *train-set* statistics (save them in the
  checkpoint dir); embed categoricals. Whole dataset fits in memory as tensors; `num_workers=0` is fastest.
- **Loss**: CE for classification, MSE/Huber for regression; metrics `acc`/`auc` or `mae`/`r2`
  (accumulate sufficient statistics).
- **log_samples**: table of features | target | prediction | abs error, worst errors first.
- Distributed is rarely needed here; still keep the template for consistency, DDP only.

## 8. Time-series forecasting
- **Data**: sliding windows `(context, horizon)` built per series; split by TIME (never random) to avoid
  leakage; standardise per series with train-period stats.
- **Model**: LSTM/GRU, TCN, or a patch-transformer. Loss: MAE/MSE or quantile (pinball) loss.
- **log_samples**: `wandb.plot.line_series` or an image of context + true future + forecast (+ quantile band).
- **Metrics**: MAE, RMSE, sMAPE, plus a naive-last-value baseline logged once for reference.

## 9. Custom architecture
Ask the user for: input/output tensors and shapes, the loss, one or two metrics, and what a "good
sample" looks like. Then follow the contract. Write the forward so every returned tensor is batch-first.

## 10. Large streaming datasets
The template uses map-style datasets + `DistributedSampler` (exact epoch semantics, trivial resume).
For data that does not fit on disk/memory (sharded files, streaming), instead: shard the shard-list by
`rank` and by DataLoader worker, give every rank the same number of samples per step (or stop on the
shortest), and resume by recording a shard/offset counter in `trainer_state.pt`. Tell the user this is a
larger change and ask before doing it.

## 11. Fine-tuning a pretrained model
Pretrained weights are allowed, pretrained *code* is not: re-implement the architecture natively in `model.py`, then
load the weights from a local checkpoint file with an explicit key mapping (`load_state_dict` after renaming keys;
assert there are no missing/unexpected keys). Never call `from_pretrained`, `torch.hub.load` or download model code at
run time. Ask the user for the weights file (or its location); if there is none, say that fine-tuning needs it and
offer to train from scratch.
Load weights on every rank before wrapping (DDP broadcasts anyway; for FSDP2 load the full state dict before
`fully_shard`, or meta-device init + `set_model_state_dict(full_state_dict=True, broadcast_from_rank0=True)`).
Use a lower LR (1e-5 to 5e-5), shorter warmup, layer-wise LR decay if the user wants it, and freeze nothing
unless asked (frozen params still need `requires_grad=False` so the smoke test does not flag them).
