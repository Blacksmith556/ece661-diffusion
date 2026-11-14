"""Train the ResNet-20 of eval/classifier.py on CIFAR-10 (local GPU) to score class-conditional (CFG) samples.
    python eval/train_classifier.py --epochs 30 --out checkpoints/resnet20.pt
Recipe (He et al. 2016, Sec. 4.2): SGD momentum 0.9, weight decay 1e-4, batch 128, lr 0.1 with cosine decay,
random 4-pixel-pad crop + horizontal flip. ~91% test accuracy in 30 epochs; a few minutes on an RTX 4060."""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from eval.classifier import ResNet20, accuracy, normalize_uint8  # noqa: E402


def augment(x_uint8, gen):
    """Random crop (4-pixel zero padding) + random horizontal flip on uint8 [B,3,32,32]; returns uint8."""
    B, _, H, W = x_uint8.shape
    xp = F.pad(x_uint8, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (B,), generator=gen)
    dy = torch.randint(0, 9, (B,), generator=gen)
    flip = torch.rand(B, generator=gen) < 0.5
    out = torch.empty_like(x_uint8)
    for i in range(B):
        crop = xp[i, :, dy[i]:dy[i] + H, dx[i]:dx[i] + W]
        out[i] = crop.flip(-1) if flip[i] else crop
    return out


def fit(model, x_uint8, y, epochs=30, batch=128, lr=0.1, device="cuda", seed=0, weight_decay=1e-4, log=None):
    """Trains in place; returns the mean cross-entropy per epoch."""
    gen = torch.Generator().manual_seed(seed)
    model = model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    n = x_uint8.shape[0]
    steps_per_epoch = max(1, n // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        tot, t0 = 0.0, time.time()
        for s in range(steps_per_epoch):
            idx = perm[s * batch:(s + 1) * batch]
            xb = normalize_uint8(augment(x_uint8[idx], gen).to(device))
            yb = y[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        losses.append(tot / steps_per_epoch)
        if log:
            log(f"epoch {ep + 1}/{epochs} loss {losses[-1]:.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data", default=os.path.join(REPO, "data"))
    ap.add_argument("--out", default=os.path.join(REPO, "checkpoints", "resnet20.pt"))
    args = ap.parse_args()
    from train import CIFARTensors
    tr = CIFARTensors(args.data, "cpu", train=True)
    te = CIFARTensors(args.data, "cpu", train=False)
    torch.manual_seed(args.seed)
    model = ResNet20()
    losses = fit(model, tr.x, tr.y, args.epochs, args.batch, args.lr, args.device, args.seed,
                 log=lambda m: print("[resnet20]", m, flush=True))
    acc, _ = accuracy(model, te.x, te.y, device=args.device)
    print(f"[resnet20] test accuracy {acc:.4f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(), "test_acc": acc, "epochs": args.epochs, "losses": losses,
                "seed": args.seed, "arch": "resnet20 (option A shortcuts)"}, args.out)
    print("[resnet20] saved", args.out)


if __name__ == "__main__":
    main()
