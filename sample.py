"""Generate sample grids from a checkpoint (always with the EMA weights).

    python sample.py --ckpt checkpoints/eps_cosine/latest.pt --sampler ddim --steps 50 --n 64
    python sample.py --ckpt checkpoints/eps_cosine/latest.pt --all          # DDPM + DDIM 10/20/50/100, same noise
"""
import argparse
import os

import torch

from diffusion.samplers import cfg_wrap, ddim_sample, ddpm_sample
from diffusion.schedules import make_schedule
from train import build_model, get_device


def load_ema_model(ckpt_path: str, device="cpu", raw=False):
    """Returns (model in eval mode with EMA weights, config, schedule). raw=True loads the live
    (non-EMA) weights: debugging only, e.g. to inspect a run long before the 0.9999 EMA has warmed up."""
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ck["config"]
    model = build_model(cfg)
    model.load_state_dict(ck["model"] if raw else ck["ema"])
    model.to(device).eval()
    sched = make_schedule(cfg["schedule"], cfg.get("T", 1000)).to(device)
    return model, cfg, sched


@torch.no_grad()
def sample_images(model, cfg, sched, xT, sampler="ddim", steps=50, eta=0.0, y=None, guidance=None, generator=None,
                  spacing="linspace", t_start=None):
    """xT: initial noise [B,3,H,W] on the model device. Returns images in [-1, 1]."""
    target = cfg["target"]
    net = model
    if guidance is not None:
        if y is None:
            raise ValueError("guidance needs labels")
        net = cfg_wrap(model, guidance)
    if sampler == "ddim":
        x = ddim_sample(net, sched, target, xT, steps=steps, eta=eta, clip_x0=True, y=y, generator=generator,
                        spacing=spacing, t_start=t_start)
    elif sampler == "ddpm":
        x = ddpm_sample(net, sched, target, xT, clip_x0=True, y=y, generator=generator)
    else:
        raise ValueError(sampler)
    return x.clamp(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="DDPM + DDIM {10,20,50,100} grids from the same noise")
    ap.add_argument("--guidance", type=float, default=None, help="CFG scale (class-conditional ckpt only)")
    ap.add_argument("--classes", default=None, help="comma list of labels (cycled) for conditional ckpts")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--raw", action="store_true", help="DEBUG: sample with live (non-EMA) weights")
    args = ap.parse_args()
    from torchvision.utils import save_image

    device, _ = get_device(args.device)
    model, cfg, sched = load_ema_model(args.ckpt, device, raw=args.raw)
    name = cfg["name"] + ("_RAW" if args.raw else "")
    out_dir = args.out_dir or os.path.join("samples", name)
    os.makedirs(out_dir, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    H = cfg.get("image_size", 32)
    xT = torch.randn(args.n, 3, H, H, generator=gen).to(device)
    y = None
    if cfg.get("num_classes") is not None:
        labels = [int(c) for c in args.classes.split(",")] if args.classes else list(range(cfg["num_classes"]))
        y = torch.tensor([labels[i % len(labels)] for i in range(args.n)], device=device)
    step_tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    jobs = [("ddpm", 1000)] + [("ddim", k) for k in (10, 20, 50, 100)] if args.all else [(args.sampler, args.steps)]
    for sampler, steps in jobs:
        x = sample_images(model, cfg, sched, xT.clone(), sampler, steps, args.eta, y, args.guidance,
                          torch.Generator().manual_seed(args.seed + 1))
        tag = f"{sampler}{steps}" + (f"_w{args.guidance:g}" if args.guidance is not None else "")
        path = os.path.join(out_dir, f"{step_tag}_{tag}.png")
        save_image((x + 1) / 2, path, nrow=int(args.n ** 0.5))
        print(f"[sample] wrote {path}")


if __name__ == "__main__":
    main()
