# Results: prediction target x noise schedule for DDPM/DDIM on CIFAR-10

Base material for the report (ECE 661, Fall 2026, group 33). Everything here is produced by the code in this repo from
scratch; raw numbers are in `docs/results/*.json`, figures in `docs/figs/`. All FIDs are **FID-10k** (10k generated samples
against the 50k CIFAR-10 training images, torch-fidelity); they are biased upward relative to the usual FID-50k and are only
comparable with each other. IS uses 10 splits. Every sample comes from the EMA weights (decay 0.9999) of the 100k-step
checkpoint, seed 0, DDIM with eta = 0 and x0_hat clipped to [-1,1] for every model.

## Models

| model | target | schedule | notes |
|---|---|---|---|
| eps_linear, eps_cosine | eps | linear / cosine | study grid |
| x0_linear, x0_cosine | x0 | linear / cosine | study grid |
| v_linear, v_cosine | v | linear / cosine | study grid |
| eps_cosine_vweight | eps | cosine | eps loss weighted by 1/alpha_t^2 (= the v loss of the implied v network); otherwise identical to eps_cosine |
| cfg_eps_cosine | eps | cosine | class-conditional, label dropout 0.1, classifier-free guidance at sampling time |

Shared setup (configs/_base.yaml): U-Net 14.5M params (base 96, ch_mult 1-2-2, attention at 16x16, dropout 0.1), T = 1000,
Adam 2e-4 with 5k warmup, batch 128, grad clip 1.0, 100k steps, fp32 eager PyTorch/XLA on one TPU v6e-1 (~6.4 h per model).
DDIM timesteps: `round(linspace(999, 0, steps))`, i.e. the first network evaluation is at t = 999 for every model.

CFG convention (`diffusion/samplers.py::cfg_wrap`; the same w in the sweep table, `docs/figs/summary/cfg_sweep.png` and the
`_w{0,2,5}` grids): `out = uncond + (1 + w) * (cond - uncond)` on the eps output, w constant across timesteps, the unconditional
pass using the learned null class. **w = 0 is the plain conditional model** (no guidance) and **w = 1 is `2 * cond - uncond`**
(Ho & Salimans's w = 1, which is "guidance scale 2" in the `s * cond - (s - 1) * uncond` convention of Imagen / Stable Diffusion,
s = 1 + w).

## Tables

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

## Key plots

- `docs/figs/summary/fid_vs_steps.png`: FID-10k and IS vs DDIM steps, all models (colour = target, dashed = cosine,
  dash-dot = eps_cosine_vweight, dotted = cfg_eps_cosine at w = 0).
- `docs/figs/summary/drift.png`: trajectory drift (MSE and LPIPS vs DDIM-1000) vs steps, log-log.
- `docs/figs/summary/x0err.png`: per-timestep x0-estimate error on 2000 test images, clipped (left) and raw (right, log).
- `docs/figs/<model>/latest_ddim{10,20,50,100}.png`, `latest_ddpm1000.png`: 8x8 grids from the same noise for every model.
- `docs/figs/<model>/loss.png`: training loss curves (losses are in different units across targets; not comparable between targets).
- `docs/figs/summary/cfg_sweep.png`: FID-10k, IS and ResNet-20 accuracy vs guidance scale w (convention printed on the axis).
- `docs/figs/summary/grids_ddim10.png`: DDIM-10 sample grids side by side, eps_cosine / v_cosine / eps_cosine_vweight (same
  noise, seed 0), for finding 5.
- Every `docs/figs/summary/*.png` also exists as a vector `.pdf` next to it (for LaTeX); all are regenerated by
  `python scripts/plot_results.py`, and `python scripts/audit_results.py` checks that every result JSON behind them is complete.
- `docs/figs/cfg_eps_cosine/latest_ddim50_w{0,2,5}.png`: guidance grids, one row per class, w = 0 / 2 / 5.

## Findings

1. **v-prediction with the cosine schedule is the best model at every sampling budget >= 20 steps.** FID-10k 11.85 at
   DDIM-100 and 12.96 at DDIM-50, vs 14.88 / 17.19 for eps_cosine and 25.16 / 26.28 for x0_cosine. x0-prediction is the
   worst target under both schedules (36.16 linear, 25.16 cosine at DDIM-100), although its x0 estimate is the best-behaved
   (clipped MSE 0.246 at t = 999, the same as v); a good x0 estimate at high noise does not make up for a poor one at low
   noise (x0 target error at t = 10 is 2-3x the eps/v error: 0.0010 vs 0.0003-0.0007).

2. **The schedule's effect depends on the target.** Cosine helps v (19.86 -> 11.85 at DDIM-100) and x0 (36.16 -> 25.16) a lot,
   but for eps it is neutral at 100 steps (13.98 linear vs 14.88 cosine) and harmful at few steps (DDIM-10: 19.96 linear vs
   47.71 cosine). The linear schedule gives 4-5x less trajectory drift for every target (DDIM-10 MSE vs DDIM-1000: 0.016 linear
   vs 0.063-0.082 cosine; LPIPS 0.023-0.033 vs 0.054-0.070), so at the same step count a linear-schedule model lands closer
   to its own 1000-step solution; cosine trades that for a better 1000-step solution for v and x0.

3. **eps-prediction breaks at t -> T under the cosine schedule, and one sampling-only change fixes most of it.** The eps
   model's raw x0 estimate at t = 999 has MSE 1.8e4 (abar_999 = 2.4e-9, so x0_hat = (x_t - sigma eps_hat)/alpha amplifies
   any eps error by 2e4); clipping bounds it at 1.24, still 5x worse than x0/v (0.25). Starting the same DDIM grid at t = 980
   instead of 999 takes eps_cosine from 47.71 to 16.96 at DDIM-10 and from 25.69 to 13.66 at DDIM-20, better than its DDIM-100
   at the study grid (14.88). Trailing spacing (999, 899, ..., 99) helps only a little (43.07 at DDIM-10, 25.69 at DDIM-20).
   For v_cosine the same change is worth 3 FID points at DDIM-10 (25.58 -> 22.62) and 0.6 at DDIM-20, consistent with its
   bounded x0 estimate at t = 999. The study tables keep the original grid so that all models are compared identically.

4. **Classifier-free guidance: FID is U-shaped in the scale, class fidelity is monotone.** On cfg_eps_cosine (DDIM-50, 10k
   samples with balanced labels) FID-10k goes 14.68 (w = 0) -> 10.48 (0.5) -> **10.10 (w = 1)** -> 12.99 (2) -> 17.24 (3) ->
   25.04 (5), while the accuracy of a ResNet-20 (89.8% on real test images) on the generated images rises from 0.80 to 0.92,
   0.96, 0.99, 0.99, 0.99 and IS peaks at w = 3 (9.18). The conditional model at w = 0 already beats the unconditional
   eps_cosine (14.68 vs 17.19 at DDIM-50), and w = 1 beats the best unconditional model (v_cosine, 12.96).

5. **Matching the loss is not enough: with the eps parameterisation the v objective is badly conditioned, and the v
   parameterisation is what makes it trainable (eps_cosine_vweight).** The run trains the eps network with exactly the v
   loss (eps MSE x 1/alpha_t^2; the unit test in tests/test_train.py checks equality with the v loss on random inputs
   incl. t = 999) and is otherwise identical to eps_cosine. It lands near neither reference: FID-10k 134.97 / 57.29 /
   35.30 / 29.70 at DDIM-10/20/50/100, vs 47.71 / 25.69 / 17.19 / 14.88 for eps_cosine and 25.58 / 16.47 / 12.96 / 11.85
   for v_cosine (IS 5.06 -> 7.20, vs 7.18 -> 8.28 and 7.28 -> 7.99); at 100 steps it is 2x worse than eps_cosine and at the
   level of x0_cosine (25.16). Under the cosine schedule the per-timestep weight 1/alpha_t^2 spans eight orders of magnitude
   (1 at t = 0 to 4e8 at t = 999), so the same objective ends at 22.0 (mean of the last 50 log points) for the eps network
   and 0.107 for the v network: the eps network cannot reduce its error near t = T (eps MSE stays ~1.5e-5 for t >= 995;
   raw x0 error at t = 999 is 6.0e3, vs 1.8e4 for eps_cosine and 0.25 for v_cosine), and those few timesteps dominate the
   loss. The weighting does act: it pulls the model toward v in the t = 980-998 band (raw x0 MSE at t = 998: 6.3 vs 18.6
   for eps_cosine, 0.25 for v_cosine) while leaving the x0 error at t <= 950 identical to eps_cosine (0.0040 vs 0.0038 at
   t = 100, 0.187 vs 0.190 at t = 950); yet its samples are visibly blurrier and less saturated
   (docs/figs/eps_cosine_vweight/ vs docs/figs/eps_cosine/), with 2x the LPIPS drift at DDIM-10 (0.137 vs 0.070) at a
   similar MSE drift (0.075 vs 0.082). Readings: (a) the v loss and the v parameterisation are not separable in practice:
   the v network predicts a bounded quantity and never divides by alpha_t, so it can optimise the objective whose
   weighting the eps network cannot follow; (b) applying that weighting to an eps network is harmful at every sampling
   budget, so "v = eps + reweighting" is an identity for the loss but not a usable training recipe; (c) the per-timestep
   x0 MSE on real test images does not predict sample quality here (the two eps models are indistinguishable on it for
   t <= 950 while their FIDs differ 2-3x), so it is a diagnostic of the t -> T failure only. Caveat: one seed per model;
   FID-10k gaps of 1-2 points are within noise, these are 15-90 points.

## Cost

Actual charges (`docs/spend.log`, `ece661 compute list`): pilot $1.19; eps_cosine $9.74; x0_cosine $10.01; v_cosine $10.01;
eps_linear $8.96; x0_linear $8.99; v_linear $9.20 (all flex-start, $1.35/h); cfg_eps_cosine $18.26 (on-demand, $2.70/h, after
flex capacity was unavailable for two days); eps_cosine_vweight $19.22 (on-demand, after 1 h without flex capacity in any zone,
2026-11-18/19). **Total $95.58**, final: every session has ended and nothing is reserved (`ece661 compute list`, 2026-11-19).
