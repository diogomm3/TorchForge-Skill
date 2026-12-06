"""Rank-0 W&B logging: weight/grad histograms+norms, activation stats/histograms, samples."""
import torch, wandb


def _hist(t, bins=64):
    t = t.detach().float().flatten()
    t = t[torch.isfinite(t)]
    if t.numel() == 0:
        return None
    if t.numel() > 200_000:  # subsample for speed
        t = t[torch.randint(t.numel(), (200_000,), device=t.device)]
    return wandb.Histogram(t.cpu().numpy(), num_bins=bins)


class ActivationRecorder:
    """Forward hooks on selected modules; only records when .active is True (log steps)."""

    def __init__(self, model):
        self.active, self.store, self.handles = False, {}, []
        for name, m in model.named_modules():
            if name and (name.endswith(("attn", "mlp")) or name in ("ln_f", "tok_emb") or
                         (name.startswith("blocks.") and name.count(".") == 1)):
                self.handles.append(m.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(mod, inp, out):
            if self.active and torch.is_tensor(out):
                self.store[name] = out.detach()
        return fn

    def collect(self):
        out = {}
        for n, a in self.store.items():
            a = a.float()
            out[f"act/{n}/mean"] = a.mean().item()
            out[f"act/{n}/std"] = a.std().item()
            out[f"act/{n}/absmax"] = a.abs().max().item()
            if a.is_floating_point() and n.startswith("blocks.") and n.count(".") == 1:
                out[f"act_hist/{n}"] = _hist(a)
        self.store = {}
        return out

    def remove(self):
        for h in self.handles: h.remove()


def param_stats(model, hist=True):
    """Call AFTER backward (DDP has already all-reduced grads) and before optimizer.step()."""
    out, gsq, psq = {}, 0.0, 0.0
    for n, p in model.named_parameters():
        w = p.detach().float()
        out[f"weights/{n}/norm"] = w.norm().item()
        psq += w.norm().item() ** 2
        if hist: out[f"weights_hist/{n}"] = _hist(w)
        if p.grad is not None:
            g = p.grad.detach().float()
            gn = g.norm().item()
            gsq += gn ** 2
            out[f"grads/{n}/norm"] = gn
            if hist: out[f"grads_hist/{n}"] = _hist(g)
    out["grads/global_norm"], out["weights/global_norm"] = gsq ** 0.5, psq ** 0.5
    return out
