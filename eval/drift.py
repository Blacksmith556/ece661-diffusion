"""Trajectory drift: distance between the k-step DDIM output and the 1000-step DDIM output of the same model
from the same initial noise (MSE in [-1,1] pixel units, and LPIPS-alex).

    python eval/drift.py --ckpt checkpoints/eps_cosine/latest.pt --n 512 --ks 10,20,50,100 --out docs/results/drift_eps_cosine.json

Reference = deterministic DDIM (eta=0) with 1000 steps, i.e. the finest discretization of the same sampling
ODE, so "same noise" is meaningful (DDPM ancestral sampling is stochastic and would not give a paired comparison).
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TORCH_HOME", os.path.join(REPO, ".cache", "torch"))
sys.path.insert(0, REPO)

import torch  # noqa: E402

from sample import load_ema_model, sample_images  # noqa: E402


def _lpips_net(device):
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


@torch.no_grad()
def drift_metrics(ckpt, n=512, ks=(10, 20, 50, 100), ref_steps=1000, seed=0, device="cuda", batch=128, use_lpips=True):
    """Returns {str(k): {"mse": float, "lpips": float (if use_lpips), "mse_std", "lpips_std"}} averaged over n images."""
    model, cfg, sched = load_ema_model(ckpt, device)
    lp = _lpips_net(device) if use_lpips else None
    gen = torch.Generator().manual_seed(seed)
    num_classes = cfg.get("num_classes")
    sums = {str(k): {"mse": [], "lpips": []} for k in ks}
    for i in range(0, n, batch):
        b = min(batch, n - i)
        xT = torch.randn(b, 3, cfg.get("image_size", 32), cfg.get("image_size", 32), generator=gen).to(device)
        y = torch.randint(0, num_classes, (b,), generator=gen).to(device) if num_classes is not None else None
        ref = sample_images(model, cfg, sched, xT, sampler="ddim", steps=ref_steps, y=y)
        for k in ks:
            xk = sample_images(model, cfg, sched, xT, sampler="ddim", steps=k, y=y)
            sums[str(k)]["mse"] += ((xk - ref) ** 2).flatten(1).mean(1).tolist()
            if lp is not None:
                sums[str(k)]["lpips"] += lp(xk, ref).flatten().tolist()
    out = {}
    for k, d in sums.items():
        mse = torch.tensor(d["mse"])
        out[k] = {"mse": mse.mean().item(), "mse_std": mse.std().item() if len(mse) > 1 else 0.0}
        if lp is not None:
            lpv = torch.tensor(d["lpips"])
            out[k].update({"lpips": lpv.mean().item(), "lpips_std": lpv.std().item() if len(lpv) > 1 else 0.0})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--ks", default="10,20,50,100")
    ap.add_argument("--ref_steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu"); cfg, step = ck["config"], ck["step"]; del ck
    t0 = time.time()
    r = drift_metrics(args.ckpt, args.n, tuple(int(v) for v in args.ks.split(",")), args.ref_steps, args.seed, args.device, args.batch)
    res = {"name": cfg["name"], "target": cfg["target"], "schedule": cfg["schedule"], "ckpt_step": step, "n": args.n,
           "ref": f"ddim{args.ref_steps}", "seed": args.seed, "seconds": round(time.time() - t0, 1), "ddim": r}
    for k, v in r.items():
        print(f"[drift] {cfg['name']} DDIM-{k} vs DDIM-{args.ref_steps}: MSE {v['mse']:.5f}  LPIPS {v.get('lpips', float('nan')):.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
