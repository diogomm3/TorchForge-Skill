"""FSDP2 image classifier training.
  python train.py [args]                       # single process
  torchrun --nproc_per_node=N train.py [args]  # N-way FSDP
"""
import argparse, math, os, time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.utils.data import DataLoader, DistributedSampler, Subset

from shapes.data import build_datasets
from shapes.dist import all_reduce_sum, setup, shard_model
from shapes.model import build_model


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/images")
    p.add_argument("--model", choices=["cnn", "vit"], default="vit")
    p.add_argument("--width", type=int, default=32, help="cnn base width")
    p.add_argument("--dim", type=int, default=128, help="vit dim")
    p.add_argument("--depth", type=int, default=4, help="vit depth")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (0=off)")
    p.add_argument("--batch_size", type=int, default=32, help="per-rank")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", help="FSDP bf16 mixed precision")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--n_samples", type=int, default=24, help="val images shown with predictions")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--project", default="shapes")
    p.add_argument("--run_name", default=None)
    p.add_argument("--wandb_mode", default=os.environ.get("WANDB_MODE", "offline"))
    return p.parse_args(argv)


def model_kwargs(a):
    return dict(width=a.width) if a.model == "cnn" else dict(dim=a.dim, depth=a.depth, heads=a.heads, patch=a.patch)


@torch.no_grad()
def evaluate(model, ds, device, rank, world, bs, ncls):
    """Each rank evaluates a disjoint slice (no duplicate padding); results are all-reduced."""
    model.eval()
    idx = list(range(rank, len(ds), world))
    loss = torch.zeros((), device=device); conf = torch.zeros(ncls, ncls, device=device)
    # FSDP forward is collective: every rank must run the same number of forward calls.
    nb = math.ceil(math.ceil(len(ds) / world) / bs)
    for b in range(nb):
        ii = idx[b * bs:(b + 1) * bs]
        if ii:
            x = torch.stack([ds[i][0] for i in ii]).to(device); y = ds.labels[ii].to(device)
        else:  # dummy batch to keep collectives aligned
            x = torch.zeros(1, 3, ds.size, ds.size, device=device); y = None
        out = model(x)
        if y is not None:
            loss += F.cross_entropy(out.float(), y, reduction="sum")
            for t, p_ in zip(y, out.argmax(1)):
                conf[t, p_] += 1
    all_reduce_sum(loss); all_reduce_sum(conf)
    model.train()
    return loss.item() / len(ds), conf.diag().sum().item() / conf.sum().item(), conf.cpu()


@torch.no_grad()
def predict_samples(model, ds, sample_idx, device):
    """All ranks must call (collective forward); only rank 0 uses the result."""
    model.eval()
    x = torch.stack([ds[i][0] for i in sample_idx]).to(device)
    pr = F.softmax(model(x).float(), -1).cpu()
    model.train()
    return pr


def main():
    a = get_args()
    rank, world, device = setup()
    torch.manual_seed(a.seed)
    train_ds, val_ds, classes = build_datasets(a.data, a.val_frac, a.seed)
    ncls = len(classes)
    os.makedirs(a.out, exist_ok=True)

    # Build on meta device -> shard -> materialize: full model never needs to fit on one device (matters at scale).
    with torch.device("meta"):
        model = build_model(a.model, ncls, **model_kwargs(a))
    n_params = sum(p.numel() for p in model.parameters())
    shard_model(model, a.bf16)
    model.to_empty(device=device)
    # to_empty leaves garbage memory: re-init everything. Layers with reset_parameters() handle themselves;
    # nn.MultiheadAttention has none (its in_proj_* are raw Parameters) and ViT cls/pos need explicit init.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.MultiheadAttention):
                torch.nn.init.xavier_uniform_(m.in_proj_weight); m.in_proj_bias.zero_()
                m.out_proj.reset_parameters(); m.out_proj.bias.zero_()
            elif hasattr(m, "reset_parameters"):
                m.reset_parameters()
        if a.model == "vit":
            model.cls.zero_(); model.pos.normal_(0, 0.02)
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p.to_local()).all()]
    assert not bad, f"non-finite params after init: {bad}"
    model.train()

    decay = [p for p in model.parameters() if p.ndim > 1]
    nodecay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0}], lr=a.lr)

    sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=a.seed, drop_last=True)
    loader = DataLoader(train_ds, a.batch_size, sampler=sampler, num_workers=a.workers, drop_last=True)
    total = a.epochs * len(loader)
    if a.max_steps: total = min(total, a.max_steps)
    sched = lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total - a.warmup)))

    run = None
    if rank == 0:
        import wandb
        run = wandb.init(project=a.project, name=a.run_name, mode=a.wandb_mode, dir=a.out, config={
            **vars(a), "world_size": world, "n_params": n_params, "classes": classes,
            "n_train": len(train_ds), "n_val": len(val_ds), "global_batch": a.batch_size * world,
            "device": str(device), "torch": torch.__version__, "fsdp": "fsdp2/fully_shard",
            "data_mean": train_ds.mean.flatten().tolist(), "data_std": train_ds.std.flatten().tolist()})
        run.summary["n_params"] = n_params
        run.define_metric("step"); run.define_metric("*", step_metric="step")
        # fixed val samples (balanced across classes) for the predictions table
        per = max(1, a.n_samples // ncls)
        sample_idx = [i for c in range(ncls) for i in (val_ds.labels == c).nonzero().flatten().tolist()[:per]]
        # class balance
        wandb.log({"data/class_counts_train": wandb.plot.bar(wandb.Table(
            data=[[c, int((train_ds.labels == i).sum())] for i, c in enumerate(classes)], columns=["class", "count"]),
            "class", "count", title="train class counts"),
            "data/train_batch_preview": [wandb.Image(train_ds.images[i].permute(1, 2, 0).numpy(), caption=classes[train_ds.labels[i]]) for i in range(8)],
            "step": 0})
        print(f"world={world} device={device} params={n_params:,} train={len(train_ds)} val={len(val_ds)} steps={total}")
    sample_idx_list = [None]
    sample_idx_list[0] = sample_idx if rank == 0 else None
    dist.broadcast_object_list(sample_idx_list, 0); sample_idx = sample_idx_list[0]

    def log_samples(step, tag):
        pr = predict_samples(model, val_ds, sample_idx, device)  # collective
        if rank == 0:
            import wandb
            tbl = wandb.Table(columns=["step", "image", "true", "pred", "correct", "conf"] + [f"p_{c}" for c in classes])
            for k, i in enumerate(sample_idx):
                t, p_ = val_ds.labels[i].item(), pr[k].argmax().item()
                img = wandb.Image(val_ds.images[i].permute(1, 2, 0).numpy(), caption=f"true={classes[t]} pred={classes[p_]} ({pr[k, p_]:.2f})")
                tbl.add_data(step, img, classes[t], classes[p_], t == p_, pr[k, p_].item(), *pr[k].tolist())
            run.log({f"samples/{tag}": tbl, "step": step})

    step, t0, best = 0, time.time(), 0.0
    done = False
    log_samples(0, "init")
    for epoch in range(a.epochs):
        sampler.set_epoch(epoch)
        for x, y in loader:
            ts = time.time()
            for g in opt.param_groups: g["lr"] = a.lr * sched(step)
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = F.cross_entropy(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)  # DTensor-aware global norm
            opt.step()
            step += 1
            if step % a.log_every == 0 or step == total:
                m = torch.stack([loss.detach(), (out.argmax(1) == y).float().mean()]); dist.all_reduce(m, op=dist.ReduceOp.AVG)
                dt = time.time() - ts
                if rank == 0:
                    d = {"step": step, "epoch": epoch + step / len(loader) - epoch, "train/loss": m[0].item(), "train/acc": m[1].item(),
                         "train/grad_norm": float(gn), "train/lr": opt.param_groups[0]["lr"], "perf/step_time_s": dt,
                         "perf/samples_per_s": a.batch_size * world / dt}
                    if device.type == "cuda": d["perf/max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                    run.log(d)
                    print(f"step {step}/{total} loss {m[0]:.4f} acc {m[1]:.3f} gn {float(gn):.3f} lr {d['train/lr']:.2e} {d['perf/samples_per_s']:.0f} img/s")
            if step >= total: done = True; break
        vl, va, conf = evaluate(model, val_ds, device, rank, world, a.batch_size, ncls)
        if rank == 0:
            import wandb
            pc = (conf.diag() / conf.sum(1).clamp_min(1)).tolist()
            d = {"step": step, "val/loss": vl, "val/acc": va, "epoch_idx": epoch,
                 **{f"val/acc_{c}": pc[i] for i, c in enumerate(classes)},
                 "val/confusion_matrix": wandb.plot.confusion_matrix(
                     y_true=[i for i in range(ncls) for j in range(ncls) for _ in range(int(conf[i, j]))],
                     preds=[j for i in range(ncls) for j in range(ncls) for _ in range(int(conf[i, j]))], class_names=classes)}
            run.log(d); best = max(best, va); run.summary["val/best_acc"] = best
            print(f"[epoch {epoch}] val loss {vl:.4f} acc {va:.3f} per-class {[round(x, 3) for x in pc]}")
        log_samples(step, f"epoch{epoch}")
        if done: break

    # full (unsharded) state dict gathered to rank 0 CPU; collective
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        path = os.path.join(a.out, "model.pt")
        torch.save({"model": sd, "args": vars(a), "classes": classes}, path)
        run.summary.update({"final/val_acc": va, "final/val_loss": vl, "total_time_s": time.time() - t0})
        print("saved", path)
        run.finish()
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
