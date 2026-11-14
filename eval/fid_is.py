"""FID and Inception Score of a checkpoint (EMA weights) at several DDIM step counts, run locally on the GPU.

    python eval/fid_is.py --ckpt checkpoints/eps_cosine/latest.pt --steps 10,20,50,100 --n 10000 \
        --out docs/results/fid_eps_cosine.json

FID is reported as FID-10k: 10k generated samples against the CIFAR-10 train set (50k images, Inception-v3 pool3,
torch-fidelity); IS uses 10 splits. Smaller sample counts bias FID upward, so FID-10k is not comparable to 50k-sample FIDs.
Samples for each step count start from the same N noise tensors (seed), so step counts are directly comparable.
Inception weights and cached CIFAR statistics go to <repo>/.cache (C: is full on the dev laptop).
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


class Uint8Dataset(torch.utils.data.Dataset):
    """Wraps a uint8 [N,3,H,W] tensor for torch-fidelity (items are uint8 CHW tensors)."""

    def __init__(self, x):
        assert x.dtype == torch.uint8 and x.dim() == 4
        self.x = x

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return self.x[i]


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()


@torch.no_grad()
def generate_uint8(ckpt, n, steps, batch=250, seed=0, device="cuda", sampler="ddim", guidance=None, classes=None,
                   spacing="linspace", t_start=None):
    """Returns uint8 [n,3,32,32]. Noise comes from a CPU generator seeded with `seed`, so the same seed gives
    the same starting noise regardless of device or step count."""
    model, cfg, sched = load_ema_model(ckpt, device)
    gen = torch.Generator().manual_seed(seed)
    out = []
    num_classes = cfg.get("num_classes")
    for i in range(0, n, batch):
        b = min(batch, n - i)
        xT = torch.randn(b, 3, cfg.get("image_size", 32), cfg.get("image_size", 32), generator=gen).to(device)
        y = None
        if num_classes is not None:
            if classes is None:
                y = torch.randint(0, num_classes, (b,), generator=gen).to(device)
            else:
                y = torch.tensor([classes[(i + j) % len(classes)] for j in range(b)], device=device)
        x = sample_images(model, cfg, sched, xT, sampler=sampler, steps=steps, y=y, guidance=guidance, generator=gen,
                          spacing=spacing, t_start=t_start)
        out.append(to_uint8(x))
    return torch.cat(out)[:n]


def compute_fid_is(samples_uint8, data_root=None, cache_root=None, cuda=None, isc_splits=10):
    import torch_fidelity
    data_root = data_root or os.path.join(REPO, "data")
    cache_root = cache_root or os.path.join(REPO, ".cache", "fidelity")
    os.makedirs(cache_root, exist_ok=True)
    m = torch_fidelity.calculate_metrics(
        input1=Uint8Dataset(samples_uint8), input2="cifar10-train", fid=True, isc=True, isc_splits=isc_splits,
        cuda=torch.cuda.is_available() if cuda is None else cuda, datasets_root=data_root, datasets_download=True,
        cache_root=cache_root, verbose=False, batch_size=128, save_cpu_ram=True)  # num_workers=0: in-memory data, Windows-safe
    return {"fid": float(m["frechet_inception_distance"]), "is_mean": float(m["inception_score_mean"]),
            "is_std": float(m["inception_score_std"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", default="10,20,50,100", help="comma list of DDIM step counts")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--guidance", type=float, default=None, help="CFG scale (conditional ckpt only)")
    ap.add_argument("--spacing", default="linspace", choices=["linspace", "trailing"],
                    help="DDIM timestep grid (sampling-only ablation; study results use linspace)")
    ap.add_argument("--t_start", type=int, default=None, help="first timestep for linspace spacing (default T-1)")
    ap.add_argument("--out", required=True, help="json file; existing entries for other step counts are kept")
    ap.add_argument("--save_samples", default=None, help="dir to also save samples as <steps>.npz (uint8)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg, ckpt_step = ck["config"], ck["step"]
    del ck
    res = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            res = json.load(f)
    res.update({"name": cfg["name"], "target": cfg["target"], "schedule": cfg["schedule"], "ckpt_step": ckpt_step,
                "n": args.n, "seed": args.seed, "guidance": args.guidance, "fid_reference": "cifar10-train (50k)",
                "spacing": args.spacing, "t_start": args.t_start})
    res["metric"] = f"FID-{args.n//1000}k vs cifar10-train (50k); IS 10 splits"
    res.setdefault("ddim", {})
    for s in [int(v) for v in args.steps.split(",")]:
        t0 = time.time()
        x = generate_uint8(args.ckpt, args.n, s, args.batch, args.seed, args.device, guidance=args.guidance,
                           spacing=args.spacing, t_start=args.t_start)
        t_gen = time.time() - t0
        if args.save_samples:
            import numpy as np
            os.makedirs(args.save_samples, exist_ok=True)
            np.savez_compressed(os.path.join(args.save_samples, f"ddim{s}.npz"), x=x.numpy())
        m = compute_fid_is(x)
        m["gen_seconds"] = round(t_gen, 1)
        res["ddim"][str(s)] = m
        print(f"[fid] {cfg['name']} step{ckpt_step} DDIM-{s}: FID-{args.n//1000}k {m['fid']:.2f}  IS {m['is_mean']:.2f}+-{m['is_std']:.2f}  "
              f"(gen {t_gen:.0f}s)", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
