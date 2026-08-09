"""Char-level GPT, DDP, full W&B logging.
  torchrun --standalone --nproc_per_node=4 train.py            (4xA100, NCCL)
  WANDB_MODE=offline torchrun --nproc_per_node=2 train.py --device cpu --max_steps 20 ...  (CPU/gloo smoke test)
"""
import argparse, os, time, math, contextlib
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import wandb
from model import GPT, GPTConfig
from data import CharData
from wandb_logging import ActivationRecorder, param_stats, _hist

p = argparse.ArgumentParser()
p.add_argument("--data", default="input.txt")
p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
p.add_argument("--n_layer", type=int, default=6); p.add_argument("--n_head", type=int, default=6)
p.add_argument("--n_embd", type=int, default=384); p.add_argument("--block_size", type=int, default=256)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--batch_size", type=int, default=64, help="PER GPU; global = this * world_size * grad_accum")
p.add_argument("--grad_accum", type=int, default=1)
p.add_argument("--max_steps", type=int, default=5000)
p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--min_lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=100); p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--bf16", action="store_true", default=None, help="default: on for cuda, off for cpu")
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--hist_every", type=int, default=100, help="weights/grads/activation histograms")
p.add_argument("--eval_every", type=int, default=250); p.add_argument("--eval_iters", type=int, default=20)
p.add_argument("--sample_every", type=int, default=500); p.add_argument("--sample_len", type=int, default=300)
p.add_argument("--ckpt_every", type=int, default=1000); p.add_argument("--out_dir", default="ckpt")
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--project", default="charlm-test"); p.add_argument("--run_name", default=None)
args = p.parse_args()

ddp = "RANK" in os.environ
rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
local_rank = int(os.environ.get("LOCAL_RANK", 0))
if args.device == "cuda":
    assert torch.cuda.is_available(), "no CUDA; use --device cpu"
    torch.cuda.set_device(local_rank); device = f"cuda:{local_rank}"
else:
    device = "cpu"
if ddp:
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
master = rank == 0
use_bf16 = args.bf16 if args.bf16 is not None else (args.device == "cuda")
amp = torch.autocast(args.device, dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

# same init on every rank (DDP also broadcasts rank 0 params); different data stream per rank
torch.manual_seed(args.seed)
gen = torch.Generator().manual_seed(args.seed + 1000 * rank)
data = CharData(args.data)
cfg = GPTConfig(data.vocab_size, args.block_size, args.n_layer, args.n_head, args.n_embd, args.dropout)
model = GPT(cfg).to(device)
n_params = sum(p.numel() for p in model.parameters())
raw = model
model = DDP(model, device_ids=[local_rank] if args.device == "cuda" else None) if ddp else model

decay = [p for p in raw.parameters() if p.dim() >= 2]; nodecay = [p for p in raw.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": nodecay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95))

def lr_at(it):
    if it < args.warmup: return args.lr * (it + 1) / args.warmup
    r = min(1.0, (it - args.warmup) / max(1, args.max_steps - args.warmup))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (args.lr - args.min_lr)

if master:
    wandb.init(project=args.project, name=args.run_name, config={**vars(args), **cfg.__dict__,
               "n_params": n_params, "world_size": world, "global_batch": args.batch_size * world * args.grad_accum})
    wandb.define_metric("step"); wandb.define_metric("*", step_metric="step")
    print(f"params={n_params/1e6:.2f}M vocab={data.vocab_size} world={world} device={device} bf16={use_bf16}", flush=True)
    rec = ActivationRecorder(raw)
    os.makedirs(args.out_dir, exist_ok=True)

@torch.no_grad()
def evaluate():
    raw.eval(); out = {}
    for split in ("train", "val"):
        tot = torch.zeros(1, device=device)
        for _ in range(args.eval_iters):
            x, y = data.batch(split, args.batch_size, args.block_size, gen, device)
            with amp: _, l = raw(x, y)   # use unwrapped module: no collectives, safe on any subset of ranks
            tot += l.detach()
        tot /= args.eval_iters
        if ddp: dist.all_reduce(tot); tot /= world  # all ranks participate (SUM/world: AVG is NCCL-only)
        out[split] = tot.item()
    raw.train(); return out

def sample():
    prompt = torch.tensor([[data.stoi.get("T", 0)]], device=device)
    return data.decode(raw.generate(prompt, args.sample_len, temperature=0.8, top_k=20)[0].tolist())

model.train(); t0 = time.time()
for step in range(args.max_steps):
    for g in opt.param_groups: g["lr"] = lr_at(step)
    log_hist = master and step % args.hist_every == 0
    if log_hist: rec.active = True
    loss_acc = torch.zeros(1, device=device)
    opt.zero_grad(set_to_none=True)
    for micro in range(args.grad_accum):
        x, y = data.batch("train", args.batch_size, args.block_size, gen, device)
        sync = contextlib.nullcontext() if (not ddp or micro == args.grad_accum - 1) else model.no_sync()
        with sync:
            with amp: _, loss = model(x, y)
            (loss / args.grad_accum).backward()
        loss_acc += loss.detach() / args.grad_accum
        if master: rec.active = False  # only first micro-batch is recorded
    if not torch.isfinite(loss_acc).all():
        raise RuntimeError(f"non-finite loss at step {step} on rank {rank}")
    # grads are all-reduced now; log BEFORE clipping so raw norms are visible
    logs = {}
    if master and step % args.log_every == 0:
        logs.update(param_stats(raw, hist=log_hist))
        if log_hist: logs.update(rec.collect())
    gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), args.clip)
    opt.step()
    if ddp: dist.all_reduce(loss_acc); loss_acc /= world
    if master and step % args.log_every == 0:
        logs.update({"step": step, "train/loss": loss_acc.item(), "train/grad_norm_preclip": gnorm.item(),
                     "lr": lr_at(step), "tokens_seen": (step + 1) * args.batch_size * args.grad_accum * world * args.block_size,
                     "time/elapsed_s": time.time() - t0})
        wandb.log(logs)
        print(f"step {step:5d} loss {loss_acc.item():.4f} gnorm {gnorm.item():.3f} lr {lr_at(step):.2e}", flush=True)
    if step % args.eval_every == 0 or step == args.max_steps - 1:
        ev = evaluate()
        if master:
            wandb.log({"step": step, "val/loss": ev["val"], "val/ppl": math.exp(ev["val"]), "eval/train_loss": ev["train"]})
            print(f"  eval step {step}: train {ev['train']:.4f} val {ev['val']:.4f}", flush=True)
    if step % args.sample_every == 0 or step == args.max_steps - 1:
        if master:  # sampling is local to rank 0 (no collectives); other ranks wait at next all-reduce
            txt = sample()
            wandb.log({"step": step, "samples": wandb.Table(columns=["step", "text"], data=[[step, txt]]),
                       "sample_text": wandb.Html(f"<pre>{txt}</pre>")})
            print(f"  sample@{step}: {txt[:120]!r}", flush=True)
    if master and (step % args.ckpt_every == 0 and step > 0 or step == args.max_steps - 1):
        torch.save({"model": raw.state_dict(), "cfg": cfg.__dict__, "chars": data.chars, "step": step},
                   os.path.join(args.out_dir, "ckpt.pt"))

if master:
    rec.remove(); wandb.finish()
if ddp: dist.destroy_process_group()
