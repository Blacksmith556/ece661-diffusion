"""Per-timestep x0 error on held-out CIFAR-10 test images: for t on a grid, MSE between the model's x0_hat
(converted from its native output with targets.to_x0_eps) and the true x0, averaged over N test images with a
fixed noise draw. Reported both unclipped and with x0_hat clipped to [-1,1] (what the sampler uses).

    python eval/x0_error.py --ckpt checkpoints/eps_cosine/latest.pt --n 2000 --out docs/results/x0err_eps_cosine.json
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch  # noqa: E402

from diffusion.targets import to_x0_eps  # noqa: E402
from sample import load_ema_model  # noqa: E402


@torch.no_grad()
def x0_error_curve(model, sched, target, x0, noise, ts, batch=500, y=None):
    """x0, noise: [N,3,H,W] on the model device. Returns [{t, mse, mse_clipped, eps_mse}] in the order of ts."""
    out = []
    ab = sched.alphas_cumprod.to(x0.device)
    for t in ts:
        se = sc = sn = 0.0
        for i in range(0, x0.shape[0], batch):
            xb, nb = x0[i:i + batch], noise[i:i + batch]
            tt = torch.full((xb.shape[0],), int(t), dtype=torch.long, device=x0.device)
            xt = sched.q_sample(xb, tt, nb)
            pred = model(xt, tt, y[i:i + batch]) if y is not None else model(xt, tt)
            x0_hat, eps_hat = to_x0_eps(target, pred, xt, ab[tt])
            se += ((x0_hat - xb) ** 2).sum().item()
            sc += ((x0_hat.clamp(-1, 1) - xb) ** 2).sum().item()
            sn += ((eps_hat - nb) ** 2).sum().item()
        n = x0.numel()
        out.append({"t": int(t), "mse": se / n, "mse_clipped": sc / n, "eps_mse": sn / n})
    return out


def load_test_images(n, data_root, device, seed=0):
    import torchvision
    ds = torchvision.datasets.CIFAR10(data_root, train=False, download=True)
    x = torch.from_numpy(ds.data[:n]).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    y = torch.tensor(ds.targets[:n], dtype=torch.long)
    return x.to(device), noise.to(device), y.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--ts", default=None, help="comma list; default 0,1,2,5,10,20,50,100,...,950,980,990,995,998,999")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.ts:
        ts = [int(v) for v in args.ts.split(",")]
    else:
        ts = sorted(set([0, 1, 2, 5, 10, 20, 50] + list(range(100, 1000, 50)) + [950, 980, 990, 995, 998, 999]))
    model, cfg, sched = load_ema_model(args.ckpt, args.device)
    step = torch.load(args.ckpt, map_location="cpu")["step"]
    x0, noise, y = load_test_images(args.n, cfg.get("data_root", os.path.join(REPO, "data")), args.device, args.seed)
    cond = cfg.get("num_classes") is not None          # conditional checkpoints get the true test labels
    curve = x0_error_curve(model, sched, cfg["target"], x0, noise, ts, y=y if cond else None)
    res = {"name": cfg["name"], "target": cfg["target"], "schedule": cfg["schedule"], "ckpt_step": step, "n": args.n,
           "seed": args.seed, "split": "cifar10-test", "labels": "true test labels" if cond else None, "curve": curve}
    for r in curve:
        print(f"[x0err] {cfg['name']} t={r['t']:4d}  x0 MSE {r['mse']:.5f} (clipped {r['mse_clipped']:.5f})  eps MSE {r['eps_mse']:.5f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
