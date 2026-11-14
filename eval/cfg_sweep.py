"""Guidance-scale sweep for the class-conditional (CFG) model: for each scale w, 10k DDIM samples with balanced labels
(label j % 10 for sample j), FID-10k / IS against CIFAR-10 train, and the accuracy of the ResNet-20 classifier
(eval/classifier.py) at recovering the conditioning label.  Guidance is constant across timesteps (cfg_wrap).
    python eval/cfg_sweep.py --ckpt checkpoints/cfg_eps_cosine/latest.pt --clf checkpoints/resnet20.pt \
        --scales 0,0.5,1,2,3,5 --steps 50 --n 10000 --out docs/results/cfg_sweep.json
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from eval.classifier import ResNet20, accuracy  # noqa: E402
from eval.fid_is import compute_fid_is, generate_uint8  # noqa: E402


def sweep(ckpt, clf, scales, steps, n, seed, device, out, meta, batch=250):
    res = dict(meta)
    res.update({"steps": steps, "n": n, "seed": seed, "labels": "j % 10 (balanced)",
                "metric": f"FID-{n // 1000}k vs cifar10-train (50k); IS 10 splits; accuracy = ResNet-20 top-1 vs label",
                "scales": []})
    y = torch.arange(n) % 10
    for w in scales:
        t0 = time.time()
        x = generate_uint8(ckpt, n, steps, batch, seed, device, guidance=float(w), classes=list(range(10)))
        m = compute_fid_is(x)
        acc, _ = accuracy(clf, x, y, device=device)
        row = {"scale": float(w), "fid": m["fid"], "is_mean": m["is_mean"], "is_std": m["is_std"],
               "accuracy": acc, "seconds": round(time.time() - t0, 1)}
        res["scales"].append(row)
        print(f"[cfg_sweep] w={w}: FID-{n // 1000}k {m['fid']:.2f}  IS {m['is_mean']:.2f}  acc {acc:.4f}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(res, f, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clf", default=os.path.join(REPO, "checkpoints", "resnet20.pt"))
    ap.add_argument("--scales", default="0,0.5,1,2,3,5")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "results", "cfg_sweep.json"))
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu")
    meta = {"name": ck["config"]["name"], "target": ck["config"]["target"], "schedule": ck["config"]["schedule"],
            "ckpt_step": ck["step"], "label_dropout": ck["config"].get("label_dropout")}
    del ck
    c = torch.load(args.clf, map_location="cpu")
    clf = ResNet20(); clf.load_state_dict(c["model"]); clf.eval()
    meta["classifier_test_acc"] = c.get("test_acc")
    sweep(args.ckpt, clf, [float(s) for s in args.scales.split(",")], args.steps, args.n, args.seed, args.device,
          args.out, meta, args.batch)


if __name__ == "__main__":
    main()
