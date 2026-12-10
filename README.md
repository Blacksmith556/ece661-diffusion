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
| loss | plain MSE on the chosen target (eps / x0 / v), no reweighting; the extra run `eps_cosine_vweight` sets `loss_weight: v_equivalent` (see below) |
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
FLEX_WAIT_MAX=3600 bash scripts/tpu_run_model.sh configs/eps_cosine_vweight.yaml 100000 9   # exit 3 after 1 h without flex capacity
ON_DEMAND=1 bash scripts/tpu_run_model.sh configs/eps_cosine_vweight.yaml 100000 8          # on-demand fallback (only with Kuo's OK)
#   -> checkpoints in /mnt/group/kuo/ece661-diffusion/checkpoints/<name>/, logs in docs/tpu_logs/, spend in docs/spend.log

# what the orchestrator does by hand, if needed
ece661 compute start --shape v6e-1 --hours 9 --zone europe-west4-a
bash scripts/sync_to_tpu.sh ece661-<id>
ssh ece661-<id> 'cd ece661-diffusion && bash scripts/tpu_setup.sh && nohup bash scripts/tpu_train.sh configs/eps_cosine.yaml 100000 >/dev/null 2>&1 </dev/null &'
ece661 compute stop <id>

# deliverables are made locally (RTX 4060) from the EMA weights; fetches the checkpoint from the bucket first
bash scripts/make_deliverables.sh eps_cosine        # -> docs/figs/eps_cosine/{loss.png, latest_ddpm1000.png, latest_ddim{10,20,50,100}.png}
python scripts/bucket.py ls kuo/ece661-diffusion/   # bucket access from the laptop (token from `ece661 bucket --token`)

# study metrics (local GPU); FID is FID-10k (10k samples)
python eval/fid_is.py  --ckpt checkpoints/eps_cosine/latest.pt --steps 10,20,50,100 --n 10000 --out docs/results/fid_eps_cosine.json
python eval/drift.py   --ckpt checkpoints/eps_cosine/latest.pt --n 512 --out docs/results/drift_eps_cosine.json
python eval/x0_error.py --ckpt checkpoints/eps_cosine/latest.pt --n 2000 --out docs/results/x0err_eps_cosine.json

# sampling-only ablation of the DDIM timestep grid (trailing spacing; linspace from t=980) on existing checkpoints
bash scripts/ablation_spacing.sh eps_cosine v_cosine   # -> docs/results/ablation_<name>_{trailing,t980}.json

# Phase 4: ResNet-20 classifier (local GPU, ~91% test acc), then the CFG guidance sweep at DDIM-50
python eval/train_classifier.py --epochs 30 --out checkpoints/resnet20.pt
python eval/cfg_sweep.py --ckpt checkpoints/cfg_eps_cosine/latest.pt --clf checkpoints/resnet20.pt --scales 0,0.5,1,2,3,5 --steps 50 --n 10000 --out docs/results/cfg_sweep.json
python poster/make_assets.py && tectonic poster/poster.tex   # poster/poster.pdf, 48 x 36 in
python paper/make_tables.py && tectonic paper/report.tex && tectonic paper/supplementary.tex   # report (NeurIPS 2026 style, templates/) + supplement; python paper/check_numbers.py checks the prose numbers
python scripts/audit_results.py                                       # every docs/results/*.json complete? (exit 1 if not)
python scripts/results_tables.py && python scripts/plot_results.py   # README tables + docs/figs/summary/*.{png,pdf} (pdf = vector, for LaTeX)
```

Run notes: `eps_cosine` (first model) resumed from the 2k-step pilot checkpoint of the identical config instead of
step 0 (train.py always passes `--resume`; the pilot's latest.pt was already in the bucket). Optimizer, EMA and
LR schedule were restored, so it is equivalent to a flex-start preemption at step 2k; the other models start at 0.
Drift reference is DDIM with 1000 steps (eta = 0, same noise), the finest discretization of the same sampling ODE.

**DDIM timestep selection and x0 clipping (identical for every model).** `diffusion/samplers.py::ddim_timesteps(T, steps)`
takes `torch.linspace(T-1, 0, steps).round()`: `steps` evenly spaced integer timesteps that always include both endpoints,
t = 999 (first network call, from pure noise) and t = 0 (last call). For DDIM-10 with T = 1000 the timesteps are
999, 888, 777, 666, 555, 444, 333, 222, 111, 0; the final update uses alpha_bar_prev = 1, i.e. the output is the clipped x0
estimate at t = 0. This is the "linspace" rule (both ends included), not the "leading" rule (0, 100, ..., 900, which never
evaluates t = 999) nor the "trailing" rule (999, 899, ..., 99, which never evaluates t = 0) in the terminology of
Lin et al. 2024. DDIM-1000 is therefore exactly all 1000 timesteps. Clipping: every model output is first converted to
(x0_hat, eps_hat) by `diffusion/targets.py::to_x0_eps`; x0_hat is then clamped to [-1, 1] and eps_hat is re-derived from
the clamped x0_hat, for the eps, x0 and v targets alike (`predict_x0_eps`, `clip_x0=True` in every sampler call, DDPM and
DDIM, in sample.py and all evaluators). So the three targets differ only in what the network predicts; the sampler update
is the same function of (x0_hat, eps_hat). The per-timestep x0-error evaluator reports both the raw and the clipped estimate.

`eps_cosine` finished 2026-11-01 22:53 UTC: 100k steps, final loss 0.0552 (mean of last 50 log points 0.0544), 6.5 h of training on one flex v6e-1 (session total 7.2 h, $9.74). Deliverables in `docs/figs/eps_cosine/`.

`x0_cosine` and `v_cosine` finished 2026-11-05 01:27 / 01:26 UTC: 100k steps each from step 0, final loss 0.0516 (x0 target) and 0.1065 (v target; losses are in different units across targets and are not comparable), 6.4 h of training each on one flex v6e-1 (session totals 7.4 h, $10.01 each). Deliverables in `docs/figs/x0_cosine/` and `docs/figs/v_cosine/`; all grids use seed 0, so the same initial noise is shown for every model.

`eps_linear` and `x0_linear` finished 2026-11-08 21:31 / 21:33 UTC: 100k steps each from step 0, final loss 0.0294 (eps target)
and 0.1116 (x0 target), 6.35 h of training each (0.22 s/step) on one flex v6e-1 (session totals 6.6 / 6.7 h, $8.96 / $8.99).
Deliverables in `docs/figs/eps_linear/` and `docs/figs/x0_linear/`.

`v_linear` finished 2026-11-10 06:23 UTC: 100k steps from step 0, final loss 0.1415 (v target), 6.4 h of training on one flex v6e-1
(flex capacity in europe-west4-a returned after ~2 h of retries; session total 6.8 h, $9.20). Deliverables in `docs/figs/v_linear/`.

`cfg_eps_cosine` (CFG model, configs/cfg.yaml: eps target, cosine schedule, 10 classes + null class, label dropout 0.1) found no
flex capacity in any zone for 130 min on 2026-11-09 and was launched on an **on-demand** v6e-1 ($2.70/h) with Kuo's explicit OK on
2026-11-13 19:15 UTC (`ON_DEMAND=1 bash scripts/tpu_run_model.sh configs/cfg.yaml 100000 8`). Finished 2026-11-14 01:58 UTC: 100k
steps from step 0, final loss 0.0538 (eps target, conditional), 6.5 h of training at 0.224 s/step; session total 6.8 h, **$18.26**.
Deliverables in `docs/figs/cfg_eps_cosine/` (unconditional-style grids with labels cycling 0..9, plus `latest_ddim50_w{0,2,5}.png`
guidance grids, one row per class).

`eps_cosine_vweight` (configs/eps_cosine_vweight.yaml, approved 2026-11-18): identical to `eps_cosine` except the loss. The per-sample
eps MSE is weighted by `1/alpha_t^2 = 1/abar_t = 1 + 1/SNR_t`, which makes it exactly the v-target loss of the implied v-prediction
(`||v - v_hat||^2 = ||eps - eps_hat||^2 / alpha_t^2`; equivalently `(1 + SNR_t) ||x0 - x0_hat||^2`). Note the request described the
weight as "(1 + SNR_t) = 1/alpha_t^2"; those two are not equal (1 + SNR_t = 1/sigma_t^2 is the x0-space weight), so the implementation
uses `1/alpha_t^2`, the one that equals the v loss, and `tests/test_train.py::test_v_equivalent_weighted_eps_loss_equals_v_loss` checks
this on random inputs including t=999. Under the cosine schedule abar_999 = 2.4e-9, so the weight reaches 4e8 and the loss is dominated
by the last ~10 timesteps (the same is true of the v loss, but the v network does not have to divide by alpha_t); a 600-step local GPU
pilot was stable (loss 5.5e5 -> 6.9e4 during warmup, no NaN). The run separates "v-style loss weighting" from "v-parameterisation".
Launched on flex 2026-11-18 16:58 UTC with a 1 h capacity limit before falling back to on-demand (Kuo's OK, 2026-11-18): no flex
capacity in any of the five zones (four reservations failed at $0, see `docs/spend.log`), so it ran **on-demand** in europe-west4-a
from 17:43 UTC. Finished 2026-11-19 00:48 UTC: 100k steps from step 0, final weighted loss 23.8 (mean of the last 50 log points 22.0;
the v_cosine loss, the same quantity for the v network, ends at 0.107), 6.6 h of training at 0.23 s/step; session total 7.1 h,
**$19.22**. Deliverables in `docs/figs/eps_cosine_vweight/`. See "Reading eps_cosine_vweight" below.

## Results so far

All FIDs in this repo are **FID-10k** (10k generated samples); they are biased upward relative to the usual 50k-sample FID and
should only be compared with each other. Raw numbers: `docs/results/{fid,drift,x0err}_<model>.json`; tables regenerated by
`python scripts/results_tables.py`.

<!-- results:start -->
**FID-10k / IS** (10k EMA samples per cell, seed 0, vs CIFAR-10 train 50k; IS over 10 splits). Lower FID / higher IS is better.

| model              | DDIM-10 FID-10k | DDIM-20 FID-10k | DDIM-50 FID-10k | DDIM-100 FID-10k | DDIM-10 IS | DDIM-20 IS | DDIM-50 IS | DDIM-100 IS |
|--------------------|-----------------|-----------------|-----------------|------------------|------------|------------|------------|-------------|
| eps_linear         | 19.96           | 16.35           | 14.84           | 13.98            | 7.54       | 7.81       | 7.88       | 7.92        |
| eps_cosine         | 47.71           | 25.69           | 17.19           | 14.88            | 7.18       | 7.83       | 8.20       | 8.28        |
| x0_linear          | 55.16           | 44.43           | 37.82           | 36.16            | 6.15       | 6.46       | 6.50       | 6.55        |
| x0_cosine          | 43.38           | 31.32           | 26.28           | 25.16            | 6.48       | 7.01       | 7.15       | 7.15        |
| v_linear           | 32.91           | 25.20           | 21.61           | 19.86            | 7.01       | 7.29       | 7.37       | 7.42        |
| v_cosine           | 25.58           | 16.47           | 12.96           | 11.85            | 7.28       | 7.68       | 7.90       | 7.99        |
| eps_cosine_vweight | 134.97          | 57.29           | 35.30           | 29.70            | 5.06       | 7.20       | 7.11       | 7.20        |
| cfg_eps_cosine     | 42.63           | 22.78           | 15.06           | 13.09            | 7.79       | 8.25       | 8.51       | 8.62        |

**Trajectory drift** vs DDIM-1000 from the same noise (512 images, seed 0): mean per-image MSE in [-1,1] pixel space / mean LPIPS (AlexNet).

| model              | DDIM-10 MSE | DDIM-20 MSE | DDIM-50 MSE | DDIM-100 MSE | DDIM-10 LPIPS | DDIM-20 LPIPS | DDIM-50 LPIPS | DDIM-100 LPIPS |
|--------------------|-------------|-------------|-------------|--------------|---------------|---------------|---------------|----------------|
| eps_linear         | 0.0157      | 0.0047      | 0.0009      | 0.0002       | 0.0230        | 0.0071        | 0.0013        | 0.0003         |
| eps_cosine         | 0.0824      | 0.0329      | 0.0060      | 0.0013       | 0.0703        | 0.0298        | 0.0064        | 0.0017         |
| x0_linear          | 0.0156      | 0.0044      | 0.0008      | 0.0002       | 0.0322        | 0.0093        | 0.0018        | 0.0005         |
| x0_cosine          | 0.0631      | 0.0213      | 0.0041      | 0.0010       | 0.0544        | 0.0174        | 0.0037        | 0.0010         |
| v_linear           | 0.0185      | 0.0053      | 0.0010      | 0.0002       | 0.0331        | 0.0101        | 0.0019        | 0.0005         |
| v_cosine           | 0.0678      | 0.0237      | 0.0044      | 0.0011       | 0.0564        | 0.0188        | 0.0038        | 0.0012         |
| eps_cosine_vweight | 0.0749      | 0.0256      | 0.0046      | 0.0011       | 0.1372        | 0.0501        | 0.0086        | 0.0019         |
| cfg_eps_cosine     | 0.0721      | 0.0261      | 0.0041      | 0.0008       | 0.0542        | 0.0214        | 0.0042        | 0.0010         |

**Per-timestep x0 error** on 2000 CIFAR-10 test images (seed 0): MSE of the model's x0 estimate after clipping to [-1,1]; unclipped value in brackets where it differs by >1%.

| model              | t=10   | t=100  | t=300  | t=500  | t=700  | t=900  | t=999             |
|--------------------|--------|--------|--------|--------|--------|--------|-------------------|
| eps_linear         | 0.0006 | 0.0090 | 0.0368 | 0.0886 | 0.1808 | 0.3147 | 0.5884 (0.76)     |
| eps_cosine         | 0.0003 | 0.0038 | 0.0147 | 0.0300 | 0.0569 | 0.1333 | 1.2436 (1.83e+04) |
| x0_linear          | 0.0010 | 0.0098 | 0.0381 | 0.0887 | 0.1779 | 0.2414 | 0.2461            |
| x0_cosine          | 0.0005 | 0.0042 | 0.0154 | 0.0309 | 0.0574 | 0.1321 | 0.2476            |
| v_linear           | 0.0007 | 0.0093 | 0.0375 | 0.0886 | 0.1779 | 0.2414 | 0.2462            |
| v_cosine           | 0.0003 | 0.0038 | 0.0148 | 0.0302 | 0.0569 | 0.1322 | 0.2476            |
| eps_cosine_vweight | 0.0003 | 0.0040 | 0.0152 | 0.0309 | 0.0576 | 0.1330 | 1.2346 (6.03e+03) |
| cfg_eps_cosine     | 0.0003 | 0.0038 | 0.0146 | 0.0296 | 0.0557 | 0.1282 | 1.2026 (1.86e+04) |

**Sampling-only ablation of the DDIM timestep grid** (same checkpoints and noise, FID-10k / IS): (a) linspace incl. t=999 = study setting; (b) trailing spacing (999, 899, ..., 99 for 10 steps, never t=0); (c) linspace starting at t=980.

| model      | timestep grid             | DDIM-10 FID / IS | DDIM-20 FID / IS |
|------------|---------------------------|------------------|------------------|
| eps_cosine | (a) linspace, t_start=999 | 47.71 / 7.18     | 25.69 / 7.83     |
| eps_cosine | (b) trailing              | 43.07 / 7.33     | 25.69 / 7.83     |
| eps_cosine | (c) linspace, t_start=980 | 16.96 / 7.91     | 13.66 / 8.13     |
| v_cosine   | (a) linspace, t_start=999 | 25.58 / 7.28     | 16.47 / 7.68     |
| v_cosine   | (b) trailing              | 24.52 / 7.40     | 17.32 / 7.65     |
| v_cosine   | (c) linspace, t_start=980 | 22.62 / 7.48     | 15.89 / 7.69     |

**CFG guidance sweep** (cfg_eps_cosine, DDIM-50, 10k samples with balanced labels, guidance constant across timesteps; classifier = ResNet-20, CIFAR-10 test accuracy 0.898).

| scale w | FID-10k | IS   | classifier accuracy |
|---------|---------|------|---------------------|
| 0       | 14.68   | 8.39 | 0.799               |
| 0.5     | 10.48   | 8.77 | 0.921               |
| 1       | 10.10   | 8.94 | 0.960               |
| 2       | 12.99   | 9.16 | 0.985               |
| 3       | 17.24   | 9.18 | 0.991               |
| 5       | 25.04   | 8.98 | 0.995               |
<!-- results:end -->

Reading the x0-error table: for the eps target the x0 estimate is x0 = (x_t - sqrt(1-abar_t) eps_hat) / sqrt(abar_t), so at
t -> T (cosine abar_T ~ 0) a small eps error is amplified enormously (unclipped MSE 1.8e4 at t=999); clipping to [-1,1] bounds
it but it stays far worse than the x0 and v targets, whose estimates are well-behaved at every t. This is the known
instability of eps-prediction near t=T and the motivation for v-prediction.

Reading the sampling-only ablation: for `eps_cosine` the study grid's first step at t=999 is the problem (the raw x0 estimate there is
garbage and clipping only bounds it); starting the same linspace grid at t=980 instead takes DDIM-10 from 47.7 to 17.0 and DDIM-20 from
25.7 to 13.7, better than the model's own DDIM-100 at the study setting (14.9). Trailing spacing (which also visits t=999 but never t=0)
helps DDIM-10 a little (43.1) and leaves DDIM-20 unchanged (25.69 vs 25.69, a coincidence within noise; the two runs differ in IS std
and the 20-step grids differ in only a few timesteps). For `v_cosine` the effects are small (25.6 -> 22.6 at DDIM-10, 16.5 -> 15.9 at
DDIM-20 with t_start=980), consistent with its well-behaved x0 estimate at t=999. The study tables above keep the original grid.

Reading the CFG sweep (`cfg_eps_cosine`, DDIM-50, 10k samples with balanced labels; classifier = ResNet-20 trained here, 89.8% CIFAR-10
test accuracy, `eval/train_classifier.py`): FID-10k is U-shaped in the guidance scale with the minimum at w=1 (10.10, vs 14.68 at w=0
and 25.04 at w=5), while classifier accuracy on the generated images rises monotonically from 0.80 (w=0) to 0.99 (w=5) and IS peaks at
w=3. Guidance trades diversity for class fidelity; the FID-optimal scale is far below the accuracy-optimal one.

**CFG convention** (`diffusion/samplers.py::cfg_wrap`, the same w everywhere in this repo: tables, `docs/figs/summary/cfg_sweep.png`,
the `_w{0,2,5}` grids): `out = uncond + (1 + w) * (cond - uncond)`, applied to the network output (eps) with w constant across
timesteps, the unconditional pass using the learned null class. So **w = 0 is the plain conditional model** (no guidance, no
unconditional pass needed) and **w = 1 is `2 * cond - uncond`**, i.e. Ho & Salimans's w = 1, which equals "guidance scale 2" in the
`s * cond - (s - 1) * uncond` convention used by Imagen / Stable Diffusion (s = 1 + w).

Reading `eps_cosine_vweight` (eps network trained with exactly the v loss, otherwise identical to `eps_cosine`): it lands near
neither reference model but below both, FID-10k 134.97 / 57.29 / 35.30 / 29.70 at DDIM-10/20/50/100 vs 47.71 / 25.69 / 17.19 / 14.88
(eps_cosine) and 25.58 / 16.47 / 12.96 / 11.85 (v_cosine). The identical objective ends at 22.0 for the eps network and 0.107 for the v
network, because the eps network cannot drive its error at t >= 995 below ~1.5e-5 (raw x0 error at t=999: 6.0e3 vs 1.8e4 for eps_cosine
and 0.25 for v_cosine), so the 4e8x-weighted last timesteps dominate the loss. Its x0 error for t <= 950 equals eps_cosine's, yet the
samples are blurrier and less saturated (2x the LPIPS drift at DDIM-10, 0.137 vs 0.070). Conclusion: matching the loss is not enough.
With the eps parameterisation the v objective is badly conditioned (the weight 1/alpha_t^2 spans eight orders of magnitude under
cosine, 1 to 4e8), so the eps network cannot reduce its error near t = T; the v parameterisation (a bounded prediction, never divided
by alpha_t) is what makes this objective trainable. Applying the weighting alone to an eps network hurts at every budget. Single seed
per model. Details and caveats in `docs/RESULTS.md`, finding 5.

## Spend (actual charges from `ece661 compute list`, flex-start v6e-1 at $1.35/h)

| model        | session h | charged $ | note                                   |
|--------------|-----------|-----------|----------------------------------------|
| pilot        | 0.9       | 1.19      | eps_cosine 2k steps (docs/PILOT_REPORT.md) |
| eps_cosine   | 7.2       | 9.74      | resumed from the pilot checkpoint      |
| x0_cosine    | 7.4       | 10.01     |                                        |
| v_cosine     | 7.4       | 10.01     |                                        |
| eps_linear   | 6.6       | 8.96      |                                        |
| x0_linear    | 6.7       | 8.99      |                                        |
| v_linear     | 6.8       | 9.20      | flex, after ~2 h of exhausted-pool retries (failed reservations charged $0) |
| cfg_eps_cosine | 6.8     | 18.26     | **on-demand** ($2.70/h), 2026-11-13 19:15 -> 2026-11-14 02:00 UTC |
| eps_cosine_vweight | 7.1 | 19.22     | **on-demand** ($2.70/h), 2026-11-18 17:43 -> 2026-11-19 00:50 UTC, after 1 h without flex capacity in any zone (four failed reservations charged $0) |
| **total**    |           | **95.58** | final; all sessions ended, nothing reserved (`ece661 compute list`, 2026-11-19). No further TPU spend. |

Per-session lines (reservation and final charge) are appended automatically to `docs/spend.log`.


## Status

- [x] Phase 1: modules, tests, tiny runs for eps/x0/v, samplers, sample grids
- [x] Phase 1: TPU pilot (eps + cosine, 2k steps, 0.22 s/step on v6e-1) and budget report: docs/PILOT_REPORT.md
- [x] Phase 2: six study models trained (100k each); FID-10k/IS at 10/20/50/100 DDIM steps; grids for all six
- [x] Phase 3: trajectory drift, per-timestep x0 error for all six; summary plots in docs/figs/summary/
- [x] Phase 4: CFG model trained (on-demand, $18.26), ResNet-20 classifier (89.8% test acc), guidance sweep w = 0, 0.5, 1, 2, 3, 5
- [x] Sampling-only DDIM grid ablation (linspace from 999 / trailing / linspace from 980) on eps_cosine and v_cosine
- [x] eps_cosine_vweight (eps target + v-equivalent loss weighting): trained on-demand 2026-11-18/19, standard eval done
- [x] docs/RESULTS.md (final tables, key plots, findings) and AI_USE.md final pass

## References

Math and architecture follow Ho et al. 2020 (DDPM), Song et al. 2021 (DDIM), Nichol & Dhariwal 2021
(cosine schedule), Salimans & Ho 2022 (v-prediction), Ho & Salimans 2022 (classifier-free guidance).
No code was copied from reference implementations; see AI_USE.md for the AI-assistance log.
