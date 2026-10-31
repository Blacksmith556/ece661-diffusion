# TPU pilot report (2026-10-31)

Run: `eps_cosine`, full-size U-Net (14.54M params), batch 128, 2000 steps, fp32 eager PyTorch/XLA 2.8.0,
one v6e-1 chip (flex-start, europe-west4-a). Session `da5a966279a13a29`.

## Measured

| quantity | value |
|---|---|
| steady-state step time (fp32 eager) | 0.219-0.226 s/step |
| wall time per 1k steps | 3.75 min (0.063 h) |
| first 100 steps (includes XLA compile) | 1.24 s/step, i.e. ~1.7 min of compile |
| 2000-step pilot wall (train only) | 10.4 min |
| checkpoint save to /mnt/group (233 MB) | ~30 s |
| final training loss at step 2000 | 0.064 (0.99 at step 100) |
| rate shown by course tooling | $1.35/h flex-start, $2.70/h on-demand; session cost ~$1.3 for 0.9 h |
| group TPU cap shown | $150 (default split; $240 needs the split changed on "My group") |

Throughput benchmark on the same session (`scripts/bench_step.py`, batch 128, last 100 of 300 steps):

| mode | ms/step |
|---|---|
| fp32 eager (used in pilot) | 225.6 |
| bf16 autocast | 241.5 |
| torch.compile (openxla) fp32 | 186.5 |
| torch.compile + bf16 | 188.2 |

bf16 does not help, so the step is host-bound (lazy-tensor tracing), not TPU-bound. Compile gives 17%.
Recommendation: keep fp32 eager (validated by the pilot); compile is an optional 17% saving.

## Cost projection for the study (7 models = 6 study + 1 CFG)

Per-model cost = N/1000 x 0.0627 h x rate + ~0.2 h setup/compile/checkpoint overhead.

| N steps | hours / model | flex $ / model | flex $ x7 | on-demand $ x7 |
|---|---|---|---|---|
| 50k | 3.1 | 4.5 | 32 | 63 |
| 80k | 5.0 | 7.0 | 49 | 98 |
| 100k | 6.3 | 8.7 | 61 | 122 |
| 150k | 9.4 | 13.0 | 91 | 182 |
| 200k | 12.5 | 17.2 | 120 | 241 |

Evaluation TPU cost (estimated, forward pass taken as 1/3 of a training step, ~75 ms per 128-batch, not yet measured):

| item | flex $ |
|---|---|
| FID/IS samples: 6 models x 10k samples x DDIM {10,20,50,100} | 2.4 |
| drift: 1000-step DDPM reference for 512 images x 6 models | 0.7 |
| CFG sweep: 6 scales x 10k samples x DDIM-50 x 2 forwards | 1.4 |
| x0-error on test set | < 0.1 |
| FID/IS computation (Inception) and ResNet-20 | $0 (local RTX 4060) |
| total eval | ~5 (on-demand ~10) |

## Recommendation

- **N = 100k steps**: ~$66 flex total including eval (~$132 if every session had to be on-demand).
  Fits the current $150 cap either way and leaves >45% margin against $240.
- Stretch option if the split is moved to $240 and flex capacity holds: N = 150k (~$96 flex; on-demand ~$192 = 20% margin).
- EMA decay 0.9999 has a 10k-step time constant: at 100k steps the EMA is fully warmed; at 2k steps (pilot) EMA samples are still noise, which is expected (raw-weight samples at 2k steps are blurry but structured, see docs/pilot/).
- Wall-clock: 6.3 h per 100k-step model; two sessions may run at once, so 7 models take ~22 h wall.

## Risks and notes

- Flex-start capacity: us-east5-a, us-east5-b and us-central1-b were all exhausted; europe-west4-a worked.
  Failed reservations cost $0. On-demand is the fallback at 2x price.
- Allowed zones: us-east5-a, us-east5-b, us-central1-b, europe-west4-a, southamerica-west1-a.
- VM needs `sudo apt-get install python3.10-venv`; torchvision must be pinned to 0.23.0 or it upgrades torch and breaks torch_xla;
  torch_xla 2.8 needs `TPU_SKIP_MDS_QUERY=1` + manual TPU env (scripts/tpu_env.sh) because the VM metadata uses the key TPU_ACCELERATOR_TYPE.
- gcsfuse mount forbids chmod: use copyfile, never shutil.copy, on /mnt/group.
- Sessions are deleted after 30 idle minutes; a running job counts as active. Checkpoints live in gs://ece661-grp-20d1-21cbc1642901 under kuo/ece661-diffusion/.
