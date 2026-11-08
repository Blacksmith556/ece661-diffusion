# ECE 661 Project: Prediction Target x Noise Schedule under Shrinking DDIM Budgets

Small DDPM/DDIM on CIFAR-10 from scratch (Topic 7, Lightweight Diffusion Models). Six models,
{eps, x0, v} x {linear, cosine}, identical in everything else, evaluated at DDIM 10/20/50/100 steps.

## Layout

```
diffusion/schedules.py   linear / cosine betas, alpha_bar, q_sample
diffusion/targets.py     eps / x0 / v targets and the single conversion to (x0_hat, eps_hat)
diffusion/unet.py        U-Net (sinusoidal t-embedding -> MLP -> every ResBlock; attention at 16x16; optional class embedding)
diffusion/ema.py         EMA of weights (decay 0.9999); all sampling uses EMA weights
diffusion/samplers.py    DDPM ancestral (1000 steps), DDIM (any step count, eta=0), constant-scale CFG wrapper
train.py                 config-driven training, loss log, EMA checkpoints, resume
sample.py                grids for any sampler / step budget
eval/                    fid_is.py, drift.py, x0_error.py, classifier.py   (Phase 2-4)
configs/                 one yaml per run (eps_linear ... v_cosine, cfg, tiny_*)
scripts/                 TPU setup / pilot / sync, plotting
tests/                   unit tests (pytest)
```

## Setup

```
python -m venv .venv && .venv/Scripts/activate        # Windows; use .venv/bin/activate on Linux
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # or the TPU stack, see scripts/tpu_setup.sh
pip install pytest pyyaml lpips torch-fidelity scipy matplotlib tqdm
pytest -q                                             # 45 tests
```

Put the course key in `.env` (`ECE661_API_KEY=...`); `.env` is git-ignored and never read by the training code.

## Hyperparameters (configs/_base.yaml)

| item | value |
|---|---|
| U-Net | base_ch 96, ch_mult (1,2,2), 2 res blocks / level, attention at 16x16, dropout 0.1, 14.5M params |
| time embedding | sinusoidal(96) -> Linear -> SiLU -> Linear (384), added in every ResBlock |
| T | 1000 |
| schedules | linear beta 1e-4 -> 0.02; cosine (s = 0.008, beta clipped at 0.999) |
| loss | plain MSE on the chosen target (eps / x0 / v), no reweighting |
| optimizer | Adam, lr 2e-4, linear warmup 5000 steps, grad clip 1.0 |
| batch | 128, random horizontal flip |
| EMA | 0.9999 |
| seed | 0 (same for all six models) |
| steps | 100k for all 7 models (approved 2026-11-01 after the pilot, docs/PILOT_REPORT.md) |
| checkpoints | latest.pt every 5k steps (resume point); numbered copies every 20k + final |
| execution | fp32 eager PyTorch/XLA on one v6e-1 (same mode for all 7 models; torch.compile not used) |
| sampler | x0_hat clipped to [-1,1] for every model; DDIM eta = 0 |

## Commands

```
# tiny smoke run (CPU/GPU, ~1 min on an RTX 4060)
python train.py --config configs/tiny_eps.yaml
python sample.py --ckpt checkpoints/tiny_eps_cosine/latest.pt --all

# study models: one command per model from the laptop (flex-start TPU session, auto-resume if it dies)
RESUME_TEST=1 bash scripts/tpu_run_model.sh configs/eps_cosine.yaml 100000   # first model also runs the resume check
bash scripts/tpu_run_model.sh configs/x0_cosine.yaml 100000                  # etc. for the other configs
#   -> checkpoints in /mnt/group/kuo/ece661-diffusion/checkpoints/<name>/, logs in docs/tpu_logs/, spend in docs/spend.log

# what the orchestrator does by hand, if needed
ece661 compute start --shape v6e-1 --hours 9 --zone europe-west4-a
bash scripts/sync_to_tpu.sh ece661-<id>
ssh ece661-<id> 'cd ece661-diffusion && bash scripts/tpu_setup.sh && nohup bash scripts/tpu_train.sh configs/eps_cosine.yaml 100000 >/dev/null 2>&1 </dev/null &'
ece661 compute stop <id>

# deliverables are made locally (RTX 4060) from the EMA weights; fetches the checkpoint from the bucket first
bash scripts/make_deliverables.sh eps_cosine        # -> docs/figs/eps_cosine/{loss.png, latest_ddpm1000.png, latest_ddim{10,20,50,100}.png}
python scripts/bucket.py ls kuo/ece661-diffusion/   # bucket access from the laptop (token from `ece661 bucket --token`)

# study metrics (local GPU)
python eval/fid_is.py  --ckpt checkpoints/eps_cosine/latest.pt --steps 10,20,50,100 --n 10000 --out docs/results/fid_eps_cosine.json
python eval/drift.py   --ckpt checkpoints/eps_cosine/latest.pt --n 512 --out docs/results/drift_eps_cosine.json
python eval/x0_error.py --ckpt checkpoints/eps_cosine/latest.pt --n 2000 --out docs/results/x0err_eps_cosine.json
```

Run notes: `eps_cosine` (first model) resumed from the 2k-step pilot checkpoint of the identical config instead of
step 0 (train.py always passes `--resume`; the pilot's latest.pt was already in the bucket). Optimizer, EMA and
LR schedule were restored, so it is equivalent to a flex-start preemption at step 2k; the other models start at 0.
Drift reference is DDIM with 1000 steps (eta = 0, same noise), the finest discretization of the same sampling ODE.

`eps_cosine` finished 2026-11-01 22:53 UTC: 100k steps, final loss 0.0552 (mean of last 50 log points 0.0544), 6.5 h of training on one flex v6e-1 (session total 7.2 h, $9.74). Deliverables in `docs/figs/eps_cosine/`.

`x0_cosine` and `v_cosine` finished 2026-11-05 01:27 / 01:26 UTC: 100k steps each from step 0, final loss 0.0516 (x0 target) and 0.1065 (v target; losses are in different units across targets and are not comparable), 6.4 h of training each on one flex v6e-1 (session totals 7.4 h, $10.01 each). Deliverables in `docs/figs/x0_cosine/` and `docs/figs/v_cosine/`; all grids use seed 0, so the same initial noise is shown for every model.


## Status

- [x] Phase 1: modules, tests, tiny runs for eps/x0/v, samplers, sample grids
- [x] Phase 1: TPU pilot (eps + cosine, 2k steps, 0.22 s/step on v6e-1) and budget report: docs/PILOT_REPORT.md
- [ ] Phase 2: six study models, FID/IS at 10/20/50/100 DDIM steps, grids
- [ ] Phase 3: trajectory drift, per-timestep x0 error
- [ ] Phase 4: CFG model, ResNet-20 classifier, guidance sweep

## References

Math and architecture follow Ho et al. 2020 (DDPM), Song et al. 2021 (DDIM), Nichol & Dhariwal 2021
(cosine schedule), Salimans & Ho 2022 (v-prediction), Ho & Salimans 2022 (classifier-free guidance).
No code was copied from reference implementations; see AI_USE.md for the AI-assistance log.
