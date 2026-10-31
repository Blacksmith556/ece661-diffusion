"""Benchmark training-step throughput on the current device for a few execution modes.

    python scripts/bench_step.py --config configs/eps_cosine.yaml --modes fp32,bf16,compile --steps 300

Reports ms/step over the last `--measure` steps (after warm-up/compile) and torch_xla compile counts.
Does not write checkpoints. Used once on the TPU pilot to decide the Phase-2 run mode.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train import load_config, build_model, get_device, diffusion_loss  # noqa: E402
from diffusion.schedules import make_schedule  # noqa: E402
from diffusion.ema import EMA  # noqa: E402


def run(mode, cfg, device, xla, steps, measure, bs):
    torch.manual_seed(0)
    sched = make_schedule(cfg["schedule"], cfg.get("T", 1000)).to(device)
    model = build_model(cfg).to(device).train()
    ema = EMA(model, decay=cfg["ema_decay"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(0)
    target = cfg["target"]

    def loss_fn(x0, t, noise):
        return diffusion_loss(model, sched, target, x0, t, noise)

    step_fn = loss_fn
    if mode == "compile":
        step_fn = torch.compile(loss_fn, backend="openxla" if xla else "inductor")
    use_bf16 = mode in ("bf16", "compile_bf16")
    if mode == "compile_bf16":
        step_fn = torch.compile(loss_fn, backend="openxla" if xla else "inductor")

    if xla:
        import torch_xla.core.xla_model as xm
        import torch_xla.debug.metrics as met
        met.clear_all()
    times = []
    acc = torch.zeros((), device=device)
    for i in range(steps):
        t0 = time.time()
        x0 = (torch.rand(bs, 3, 32, 32, generator=gen) * 2 - 1).to(device)
        t = torch.randint(0, cfg.get("T", 1000), (bs,), generator=gen).to(device)
        noise = torch.randn(bs, 3, 32, 32, generator=gen).to(device)
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.autocast(device_type="xla" if xla else "cuda", dtype=torch.bfloat16):
                loss = step_fn(x0, t, noise)
        else:
            loss = step_fn(x0, t, noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        opt.step()
        ema.update(model)
        acc = acc + loss.detach()
        if xla:
            xm.mark_step()
        if (i + 1) % 100 == 0:
            _ = acc.item()
            acc = torch.zeros((), device=device)
        if xla and i == steps - 1:
            xm.wait_device_ops()
        times.append(time.time() - t0)
    tail = times[-measure:]
    ms = 1000 * sum(tail) / len(tail)
    extra = ""
    if xla:
        import torch_xla.debug.metrics as met
        rep = met.short_metrics_report().splitlines()
        comp = [l for l in rep if "CompileTime" in l or "ExecuteTime" in l or "aten::" in l]
        extra = " | " + "; ".join(l.strip()[:60] for l in comp[:6])
    print(f"[bench] mode={mode:13s} bs={bs}  {ms:7.1f} ms/step (last {len(tail)}), loss {float(loss.detach()):.4f}{extra}", flush=True)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eps_cosine.yaml")
    ap.add_argument("--modes", default="fp32,bf16,compile")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--measure", type=int, default=100)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device, xla = get_device(args.device)
    bs = args.bs or cfg["batch_size"]
    print(f"[bench] device={device} xla={xla} params={sum(p.numel() for p in build_model(cfg).parameters())/1e6:.2f}M")
    for mode in args.modes.split(","):
        try:
            run(mode, cfg, device, xla, args.steps, args.measure, bs)
        except Exception as e:  # report and continue with the next mode
            print(f"[bench] mode={mode} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
