"""Config-driven DDPM training.

    python train.py --config configs/eps_cosine.yaml [--steps N] [--resume]

Hot loop is XLA friendly: static shapes, no .item() except at log points, no data-dependent
Python control flow. All sampling later uses the EMA weights saved in the checkpoint.
"""
import argparse
import copy
import csv
import json
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from diffusion.ema import EMA
from diffusion.schedules import make_schedule
from diffusion.targets import make_target
from diffusion.unet import UNet


# ----------------------------------------------------------------------------- config
def load_config(path: str) -> dict:
    """Load a yaml; if it has `base: other.yaml`, merge on top of that (one level of nesting ok)."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        base_cfg = load_config(os.path.join(os.path.dirname(path), base))
        merged = copy.deepcopy(base_cfg)
        for k, v in cfg.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = v
        cfg = merged
    return cfg


def build_model(cfg: dict) -> UNet:
    m = cfg["model"]
    return UNet(in_ch=3, base_ch=m["base_ch"], ch_mult=tuple(m["ch_mult"]), num_res_blocks=m["num_res_blocks"],
                attn_resolutions=tuple(m["attn_resolutions"]), dropout=m["dropout"], image_size=cfg.get("image_size", 32),
                num_classes=cfg.get("num_classes"))


# ----------------------------------------------------------------------------- device
def get_device(name: str = "auto"):
    """Returns (device, is_xla)."""
    if name in ("auto", "xla", "tpu"):
        try:
            import torch_xla.core.xla_model as xm  # noqa
            return xm.xla_device(), True
        except ImportError:
            if name != "auto":
                raise
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), False
    return torch.device("cpu"), False


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ----------------------------------------------------------------------------- data
class CIFARTensors:
    """Whole CIFAR-10 train set in memory as uint8 [N,3,32,32]; static-shape random batches."""

    def __init__(self, root: str, device, train: bool = True):
        import torchvision
        ds = torchvision.datasets.CIFAR10(root, train=train, download=True)
        self.x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().to(device)   # uint8
        self.y = torch.tensor(ds.targets, dtype=torch.long, device=device)
        self.n = self.x.shape[0]
        self.device = device

    def batch(self, bs: int, gen: torch.Generator, hflip: bool = True):
        idx = torch.randint(0, self.n, (bs,), generator=gen).to(self.device)
        x = self.x[idx].float() / 127.5 - 1.0
        y = self.y[idx]
        if hflip:
            flip = (torch.rand(bs, generator=gen) < 0.5).to(self.device).view(-1, 1, 1, 1)
            x = torch.where(flip, x.flip(-1), x)
        return x, y


# ----------------------------------------------------------------------------- loss / step
LOSS_WEIGHTS = (None, "v_equivalent")


def diffusion_loss(model, sched, target: str, x0, t, noise, y=None, loss_weight=None):
    """MSE between the network output and the target.  loss_weight=None: plain mean.  loss_weight='v_equivalent':
    the per-sample MSE is weighted by 1/alpha_t^2 = 1/abar_t = 1 + 1/SNR_t, which for target='eps' makes the loss
    identical to the v-target loss of the implied v-prediction (||v - v_hat||^2 = ||eps - eps_hat||^2 / alpha_t^2);
    the same quantity equals (1 + SNR_t) ||x0 - x0_hat||^2.  Weights are a gather on a fixed table (XLA-friendly)."""
    xt = sched.q_sample(x0, t, noise)
    out = model(xt, t, y) if y is not None else model(xt, t)
    ab = sched.alphas_cumprod.to(t.device)[t]
    tgt = make_target(target, x0, noise, ab)
    if loss_weight is None:
        return F.mse_loss(out, tgt)
    if loss_weight == "v_equivalent":
        per_sample = ((out - tgt) ** 2).flatten(1).mean(1)
        return (per_sample / ab.to(per_sample.dtype)).mean()
    raise ValueError(f"unknown loss_weight {loss_weight!r}; use one of {LOSS_WEIGHTS}")


def train_step(model, opt, ema, sched, target, x0, t, noise, y=None, grad_clip=1.0, xla=False, loss_weight=None):
    opt.zero_grad(set_to_none=True)
    loss = diffusion_loss(model, sched, target, x0, t, noise, y, loss_weight)
    loss.backward()
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, foreach=False)
    if xla:
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(opt)
    else:
        opt.step()
    ema.update(model)
    return loss.detach()


def lr_at(step, base_lr, warmup):
    return base_lr * min(1.0, (step + 1) / max(1, warmup))


# ----------------------------------------------------------------------------- checkpoint
def save_ckpt(path, model, ema, opt, step, cfg):
    tmp = path + ".tmp"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "ema": {k: v.cpu() for k, v in ema.state_dict().items()},
                "opt": opt.state_dict(), "step": step, "config": cfg}, tmp)
    os.replace(tmp, path)


def truncate_log(path, keep_upto_step):
    """Keep the header and the rows with step <= keep_upto_step (rewritten atomically)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    head, body = rows[0], [r for r in rows[1:] if r and int(r[0]) <= keep_upto_step]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(body)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override total training steps")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda|xla")
    ap.add_argument("--resume", action="store_true", help="resume from checkpoints/<name>/latest.pt")
    ap.add_argument("--out_root", default=None, help="override output root (default from config or '.')")
    ap.add_argument("--save_every", type=int, default=None, help="override: refresh latest.pt every k steps")
    ap.add_argument("--keep_every", type=int, default=None, help="override: keep a numbered checkpoint every k steps")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k in ("steps", "save_every", "keep_every"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    out_root = args.out_root or cfg.get("out_root", ".")
    name = cfg["name"]
    ckpt_dir = os.path.join(out_root, "checkpoints", name)
    run_dir = os.path.join(out_root, "runs", name)
    os.makedirs(ckpt_dir, exist_ok=True); os.makedirs(run_dir, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(ckpt_dir, "config.yaml"))
    with open(os.path.join(ckpt_dir, "config_resolved.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    seed_all(cfg["seed"])
    device, xla = get_device(args.device)
    print(f"[train] {name}: target={cfg['target']} schedule={cfg['schedule']} loss_weight={cfg.get('loss_weight')} "
          f"device={device} xla={xla}")

    sched = make_schedule(cfg["schedule"], cfg.get("T", 1000)).to(device)
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params: {n_params/1e6:.2f}M")
    ema = EMA(model, decay=cfg["ema_decay"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    start_step = 0
    latest = os.path.join(ckpt_dir, "latest.pt")
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu")
        model.load_state_dict(ck["model"]); ema.load_state_dict({k: v.to(device) for k, v in ck["ema"].items()})
        opt.load_state_dict(ck["opt"]); start_step = ck["step"]
        print(f"[train] resumed from step {start_step}")

    data = CIFARTensors(cfg.get("data_root", "data"), device)
    gen = torch.Generator().manual_seed(cfg["seed"] + start_step)
    bs, T, target = cfg["batch_size"], cfg.get("T", 1000), cfg["target"]
    cond = cfg.get("num_classes") is not None
    p_drop = cfg.get("label_dropout", 0.1)
    null_class = model.null_class

    log_path = os.path.join(run_dir, "loss.csv")
    if start_step > 0 and os.path.exists(log_path):
        truncate_log(log_path, start_step)   # drop rows a dead session logged after its last checkpoint
    log_f = open(log_path, "a", newline="")
    log_w = csv.writer(log_f)
    if start_step == 0:
        log_w.writerow(["step", "loss", "lr", "time"])
    log_every, save_every, steps = cfg["log_every"], cfg["save_every"], cfg["steps"]
    keep_every = cfg.get("keep_every", save_every)
    acc = torch.zeros((), device=device)
    t0 = time.time(); t_log = t0
    model.train()
    for step in range(start_step, steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg["lr"], cfg.get("warmup", 0))
        x0, y = data.batch(bs, gen)
        t = torch.randint(0, T, (bs,), generator=gen).to(device)
        noise = torch.randn(x0.shape, generator=gen).to(device)
        if cond:
            drop = (torch.rand(bs, generator=gen) < p_drop).to(device)
            y = torch.where(drop, torch.full_like(y, null_class), y)
        else:
            y = None
        loss = train_step(model, opt, ema, sched, target, x0, t, noise, y, cfg.get("grad_clip", 1.0), xla,
                          cfg.get("loss_weight"))
        acc = acc + loss
        if xla:
            import torch_xla.core.xla_model as xm
            xm.mark_step()
        if (step + 1) % log_every == 0:
            now = time.time()
            mean_loss = (acc / log_every).item()
            acc = torch.zeros((), device=device)
            print(f"step {step+1:>7d}  loss {mean_loss:.5f}  lr {opt.param_groups[0]['lr']:.2e}  "
                  f"{(now - t_log)/log_every*1000:.1f} ms/step  elapsed {(now - t0)/60:.1f} min", flush=True)
            log_w.writerow([step + 1, f"{mean_loss:.6f}", f"{opt.param_groups[0]['lr']:.3e}", f"{now - t0:.1f}"])
            log_f.flush(); os.fsync(log_f.fileno())   # gcsfuse uploads on fsync, so a dead session keeps its rows
            t_log = now
        if (step + 1) % save_every == 0 or step + 1 == steps:
            save_ckpt(latest, model, ema, opt, step + 1, cfg)
            if (step + 1) % keep_every == 0 or step + 1 == steps:
                shutil.copyfile(latest, os.path.join(ckpt_dir, f"ckpt_{step+1:07d}.pt"))
            print(f"[train] saved checkpoint at step {step+1}", flush=True)
    log_f.close()
    print(f"[train] done. total time {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
