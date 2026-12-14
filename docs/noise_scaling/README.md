# Noise scaling of the factored-plateau escape time

Task: [../noise_scaling_task.md](../noise_scaling_task.md). Status: **Phase 1 done; Phases 2–4 are set up and
ready to run, but no long training has been run yet** (the dev machine has no usable GPU). The final
report (`report.md`) gets written once the sweeps have finished.

## What is where

| Folder | Contents |
|---|---|
| [theory/](theory/) | Exact quantities, no training: `theory_<setting>` (plateau gap and gradient-signal spectrum vs eps, [bsg/theory.py](../../bsg/theory.py)), `factored_refs_<setting>` (the candidate factored predictors, [scripts/factored_refs.py](../../scripts/factored_refs.py)), [gap_vs_eps.png](theory/gap_vs_eps.png) (the gap in all settings, [scripts/plot_gap_vs_eps.py](../../scripts/plot_gap_vs_eps.py)). Settings: `sharp`, `intermediate`, `paper` (3 Mess3), `paper5` (3 Mess3 + 2 Bloch Walks) |
| [b5000/pilot/](b5000/pilot/) | Pilot, batch 5000: [scaling.csv](b5000/pilot/scaling.csv), the `bsg.scaling` times and censoring per run and seed |
| [b5000/fitcheck/](b5000/fitcheck/) | Fitting check at eps = 0, batch 5000: summary over the three settings, one folder per run |
| [b5000/window/](b5000/window/) | Large-eps pilot, batch 5000: summary, one folder per run |

In general `b<batch>/<stage>/` holds what compares a stage's runs and `b<batch>/<stage>/<run>/` the files of one
run. The run folders above so far contain only `curves.png`, and the pilot has none yet; exporting the runs (below)
adds their data.

## How to run the rest

Full setup and run instructions for a Windows GPU machine (Python, CUDA PyTorch, batch and memory
options, troubleshooting): **[SETUP.md](SETUP.md)**. In short, from the repository root on the GPU machine:

```bash
python scripts/noise_scaling.py phase2     # throughput (2 x 200 steps), pilot sweep, budget plan; then stop
# review: runs/noise_scaling_pilot/*/curves.png, runs/noise_scaling_pilot/scaling/, the printed plan
python scripts/noise_scaling.py phase3     # Adam sweep, SGD lr scan + SGD sweep, analysis -> docs/noise_scaling/
```

Every stage is a restartable sweep: finished runs are skipped and failed runs are recorded in `failed.json`.
Before each sweep, the script prints how many runs remain and, after `throughput`, an estimate of the
GPU-hours. Single stages: `throughput`, `pilot`, `plan`, `adam`, `sgd`, `analyze`; `--dry-run` prints the
commands. Overrides for every run go after `--`, e.g. `python scripts/noise_scaling.py adam -- device=cuda:1`.

`--batch B` runs every stage at batch B and keeps that study in its own folders (`runs/b<B>/`,
`configs/sweeps/b<B>/`, `docs/noise_scaling/b<B>/`), so studies at different batch sizes never mix; pass
the same `--batch` to every stage. `--micro N` caps the sequences per micro-batch over all seeds and picks
`grad_accum` accordingly (~3.3 GB per 10000 sequences): default 12500 for 8 GB GPUs, 25000 for 16 GB.

Every finished run is also copied with its plots (no weights) to `docs/noise_scaling/<stage>/<run>/`, or
`docs/noise_scaling/b<B>/<stage>/<run>/` with `--batch B`. Failed runs stay in `runs/` only. Runs that finished
before this was added can be exported without training anything, e.g. the batch-5000 pilot:

```bash
python -m bsg.sweep configs/sweeps/noise_scaling_pilot.yaml --export-only --export docs/noise_scaling/b5000/pilot --set out_dir=runs/b5000
```

| Stage | What it does | Output |
|---|---|---|
| `throughput` | 200 steps at the configured batch with 2 seeds and with 4 seeds (`grad_accum 2`); then the (upper-bound) time of every stage | s/step, eval s/checkpoint, peak memory (`runs/noise_scaling_throughput/b<batch>/*/done.json`) |
| `fitcheck` | diagnostic: [`noise_scaling_fitcheck`](../../configs/sweeps/noise_scaling_fitcheck.yaml), eps = 0 for the sharp, intermediate (0.1, 0.8) and paper factor settings, 2 seeds, 30k steps; fitting error vs steps, extrapolated to the step at which it falls below half the gap for each eps | `docs/noise_scaling/b<B>/fitcheck/` |
| `pilot` | [`noise_scaling_pilot`](../../configs/sweeps/noise_scaling_pilot.yaml): eps 0.02 (30k steps) and 0.002 (60k steps) at Adam 5e-4, plus eps 0.02 at lr 1e-3 (30k), 2 seeds | `runs/noise_scaling_pilot/`, `curves.png` per run |
| `plan` | `bsg.scaling plan`: one line per pilot run (failed? plateau reached? onset, escape), then the onset at the largest eps (lr 5e-4), extrapolated to the grid under slopes −0.5 and −1 against ΔL_tok; budget = 3 × the slope −1 prediction, ∝ 1/lr | prints the table and GPU-hours, rewrites [`noise_scaling_adam.yaml`](../../configs/sweeps/noise_scaling_adam.yaml) |
| `adam` | 8 eps × lr {2.5e-4, 5e-4} × 4 seeds; with `plan --lrs 5e-4 1e-3` the arm becomes {5e-4, 1e-3} (about half the steps) if the 1e-3 pilot was stable and escaped | `runs/noise_scaling_adam/` |
| `sgd` | lr scan [`noise_scaling_sgd_lrscan`](../../configs/sweeps/noise_scaling_sgd_lrscan.yaml) (lr 0.03–3 at eps 0.02); picks the largest stable lr that reaches the factored plateau; writes and runs [`noise_scaling_sgd.yaml`](../../configs/sweeps/noise_scaling_sgd.yaml) (4 eps × 4 seeds, momentum 0) | `runs/noise_scaling_sgd*/` |
| `analyze` | `bsg.scaling`: times, censoring, theory join, bootstrap fits, plots | `scaling.csv`, `scaling_fits.csv`, `scaling_*.png`, `final_n95_vs_modes.png` here |

The shipped `noise_scaling_adam.yaml` has **preliminary** step budgets: 3 × the larger of the slope −0.5 and
slope −1 predictions, anchored at the paper's onset (27k steps at eps 0.1, where ΔL_tok = 3e-6 for the
paper's factors), from 20k (eps 0.02, lr 5e-4) to 130k steps (eps 0.002, lr 2.5e-4). The `plan` stage
replaces these with budgets from the measured pilot onsets. Read its printed estimate before starting
`phase3`. Runs that end before onset are kept and marked as censored, never silently dropped.

Budgets are upper bounds: with `train.stop_after_exit` (set in `noise_scaling.yaml`), a run stops once
all its members have recovered half the factored gap, after 50% more steps so the transition is fully
recorded. The `throughput` stage prints the (upper-bound) time of every stage.

**Batch size: 5000 for every run** (deviation from the paper's 25000). Measured on an RTX 5070 laptop
GPU at batch 25000: 0.95 s/step with 2 seeds (4.1 GB with `grad_accum 4`), 1.8 s/step with 4 seeds, which
would put the whole study at ~5 weeks. At 5000 the estimate is ~1 week as an upper bound (before early
stopping), assuming time scales with sequences per step. `throughput` re-measures at 5000. Smaller
batches mean noisier gradients relative to the escape signal, and onset times are not directly
comparable with the paper's Fig. 4b; the slope comparison across eps is unaffected because the batch is
the same for all runs. The free-energy fit uses n = steps × 5000 sequences seen.

## Pilot at batch 5000 (RTX 5070 laptop): the loss plateau is not resolved

Three pilot runs (eps 0.02 and 0.002 at Adam 5e-4, eps 0.02 at 1e-3; 2 seeds; 30k / 60k steps):

- The factored **geometry** forms quickly, as in the paper: n95 at layers 2–4 drops from ~32 to ~7 by
  step ~100 and the factor subspaces become orthogonal.
- The **loss** keeps improving slowly within that representation: KL to `factored` and to `bayes`
  fall together as ~t^-0.5, reaching ~1e-3 nats/token at 30k steps and 4.9e-4 at 60k. The curves for
  eps 0.02 and 0.002 are almost identical, so this is fitting error of the sharp factors, not the
  noise. It stays 3x (eps 0.02, gap 2.75e-4) to 100x (eps 0.002, gap 4.4e-6) above the gap, so no
  member ever came within half the gap of `factored`, and the KL-based plateau entry never happened.
- At eps 0.02 the model nevertheless starts **leaving** the factored solution: from ~1-2e4 steps
  KL to `bayes` drops below KL to `factored`, and at lr 1e-3 n95 rises from 7 to ~10 (one seed 14).
  The escape begins while the model is still converging.
- Consequence: with this setup, onset times on the eps 0.002–0.02 grid would mostly measure
  convergence speed (if the escape starts when the fitting error reaches the gap and the error falls
  as t^-0.5, onset ∝ ΔL^-2), not the plateau escape both theories describe.

Analysis changes made in response (`bsg.scaling`):
- **Geometric plateau entry:** without a KL entry, the n95 onset is measured from the first checkpoint
  at which n95 at the final layer has collapsed to the factored dimension (≤ 6 + 2 for three Mess3,
  3 consecutive checkpoints); `entry_kind` records which entry was used.
- **Convergence flag:** `excess_over_gap_at_onset` (excess loss / gap at onset; ~1 on a real plateau)
  and `convergence_limited` (> 2). Every fit is reported for all rows and for the subset without
  convergence-limited onsets.
- **Fitting-precision check** (`fitcheck` stage) to choose a factor setting and eps range where the
  gap is well above the reachable fitting error; theory for the intermediate setting:
  [theory_intermediate.csv](theory/theory_intermediate.csv).

## Fitting-precision check and batch 25000: only eps above ~0.05 is resolvable

**Fitting check** at eps = 0 (factored = Bayes, so the excess loss is pure fitting error). Batch 5000,
Adam 5e-4, 2 seeds, 30k steps; files in [b5000/fitcheck/](b5000/fitcheck/):

| setting (x, alpha) | error at 1k | 10k | 30k | power law |
|---|---|---|---|---|
| sharp (0.05, 0.85) | 5.1e-3 | 1.4e-3 | 7.0e-4 | t^-0.56 |
| intermediate (0.1, 0.8) | 3.2e-3 | 1.1e-3 | 5.3e-4 | t^-0.58 |
| paper (0.15, 0.6) | 7.2e-4 | 2.3e-4 | 1.2e-4 | t^-0.60 |

Extrapolated steps until the error is below half the gap
([fitcheck_resolve.csv](b5000/fitcheck/fitcheck_resolve.csv)):

| eps | sharp | intermediate | paper |
|---|---|---|---|
| 0.002 | 1.0e9 | — | — |
| 0.02 | 6.3e5 | 5.2e6 (0.022) | 4.6e9 (0.022) |
| 0.054 | 4.4e4 | 4.1e5 | 3.1e8 |
| 0.085 | 1.6e4 | 1.3e5 | 9.1e7 |
| 0.13 | 6.2e3 | 5.2e4 | 3.1e7 |
| 0.21 | 2.9e3 | 2.5e4 | 1.3e7 |
| 0.32 | 2.0e3 | 1.8e4 | 9.4e6 |

- The fitting error at eps = 0 matches the excess loss of the eps 0.02 / 0.002 pilots (7.0e-4 vs
  9.4e-4 at 30k), confirming that the pilots' slow decline is fitting, not noise.
- The decline of the probe R² for the joint belief (sharp: 0.97 → 0.88 after ~3e3 steps) also
  happens at eps = 0: it comes with fitting the factored solution more precisely, not with the noise.
- **The proposed grid (sharp, eps 0.002–0.02) is not usable:** 6e5 to 1e9 steps before the plateau
  would even be resolved. The paper's setting is out at every eps.
- **Usable window:** sharp at eps ≈ 0.05–0.3 (resolved after 2e3–4e4 steps), optionally intermediate
  at eps ≈ 0.13–0.32. The gap only varies ~6x across the sharp window (~9x with intermediate), because
  it peaks near eps 0.3. That is enough to tell onset ∝ ΔL^-0.5 (3x) from ΔL^-1 (9x) apart, but with
  less margin than planned.

**Batch 25000** (pilot on an RTX 5080, same three runs): the excess loss is ~2.2x lower than at batch
5000 at the same step (eps 0.02: 4.5e-4 at 30k, eps 0.002: 2.2e-4 at 60k), about √5, still falling as
~t^-0.5. That saves ~4x in steps, but each step costs ~5x more, so batch 25000 does not help in wall
time. At eps 0.02 the escape again starts while converging (excess 1.6x the gap at 30k).

Next: the large-eps pilot (`window` stage; sharp eps 0.08 and 0.2, intermediate eps 0.2) checks
whether in that window the model first reaches the factored plateau and only then escapes.

## Phase 1: exact plateau quantities

`python -m bsg.theory` ([bsg/theory.py](../../bsg/theory.py)): three Mess3 factors, ctx 8, BOS, float64,
500k sequences per eps, the same generator seed for every eps (common random numbers). The relative SE
of ΔL_tok is ≤ 0.3% everywhere, well below the required 2%. Checks (in `tests/test_theory.py`): ΔL and C
are ~1e-17 at eps = 0, ΔL matches `reference_summary` to 1e-8 relative, and tr C_χ/2ΔL = 0.997–1.000 at
eps = 1e-3.

![sharp](theory/theory_sharp.png)
![paper](theory/theory_paper.png)

CSVs: [theory_sharp.csv](theory/theory_sharp.csv), [theory_paper.csv](theory/theory_paper.csv) (per position:
`*_per_position.csv`). ★ marks the proposed sweep grid. In the tables, s_1 is the square root of the mean
eigenvalue of the leading near-degenerate cluster (n_top modes). s_1²/ΔL uses the largest sampled
eigenvalue. "pairwise share" is the fraction of tr C in two-factor interaction directions.

**sharp** (n = 500,000 sequences per eps)

| eps | ΔL_tok | ±SE | d ln ΔL/d ln eps | s_1 (cluster mean) | d ln s_1/d ln eps | s_1²/ΔL | n_top | modes 95% | PR | pairwise share | tr C_χ/2ΔL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 1.126e-06 | 0.3% | 1.96 | 1.015e-04 | 0.98 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.997 |
| 0.00156 | 2.684e-06 | 0.3% | 1.95 | 1.567e-04 | 0.97 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.996 |
| 0.002 ★ | 4.355e-06 | 0.3% | 1.94 | 1.996e-04 | 0.97 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.995 |
| 0.00243 | 6.352e-06 | 0.3% | 1.93 | 2.410e-04 | 0.96 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.994 |
| 0.00278 ★ | 8.226e-06 | 0.3% | 1.91 | 2.743e-04 | 0.96 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.993 |
| 0.00379 | 1.481e-05 | 0.3% | 1.88 | 3.679e-04 | 0.95 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.991 |
| 0.00386 ★ | 1.535e-05 | 0.3% | 1.88 | 3.745e-04 | 0.95 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.991 |
| 0.00537 ★ | 2.840e-05 | 0.3% | 1.85 | 5.091e-04 | 0.94 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.989 |
| 0.0059 | 3.384e-05 | 0.3% | 1.84 | 5.557e-04 | 0.93 | 0.0093 | 12 | 24 | 22.7 | 0.65 | 0.988 |
| 0.00746 ★ | 5.175e-05 | 0.3% | 1.80 | 6.866e-04 | 0.89 | 0.0093 | 12 | 24 | 22.8 | 0.65 | 0.985 |
| 0.0092 | 7.537e-05 | 0.3% | 1.77 | 8.276e-04 | 0.88 | 0.0093 | 12 | 24 | 22.8 | 0.65 | 0.982 |
| 0.0104 ★ | 9.350e-05 | 0.3% | 1.75 | 9.211e-04 | 0.86 | 0.0092 | 12 | 24 | 22.8 | 0.65 | 0.981 |
| 0.0143 | 1.625e-04 | 0.3% | 1.66 | 1.211e-03 | 0.87 | 0.0092 | 12 | 24 | 22.9 | 0.65 | 0.975 |
| 0.0144 ★ | 1.636e-04 | 0.3% | 1.66 | 1.215e-03 | 0.87 | 0.0092 | 12 | 24 | 22.9 | 0.65 | 0.975 |
| 0.02 ★ | 2.818e-04 | 0.3% | 1.62 | 1.588e-03 | 0.79 | 0.0091 | 12 | 24 | 22.9 | 0.64 | 0.969 |
| 0.0224 | 3.369e-04 | 0.3% | 1.59 | 1.733e-03 | 0.77 | 0.0090 | 12 | 24 | 22.9 | 0.64 | 0.966 |
| 0.0349 | 6.691e-04 | 0.2% | 1.49 | 2.420e-03 | 0.72 | 0.0089 | 12 | 24 | 23.1 | 0.64 | 0.954 |
| 0.0543 | 1.261e-03 | 0.2% | 1.37 | 3.280e-03 | 0.65 | 0.0086 | 12 | 24 | 23.3 | 0.63 | 0.940 |
| 0.0847 | 2.265e-03 | 0.2% | 1.24 | 4.329e-03 | 0.58 | 0.0084 | 12 | 24 | 23.4 | 0.62 | 0.925 |
| 0.132 | 3.803e-03 | 0.2% | 1.06 | 5.510e-03 | 0.48 | 0.0081 | 12 | 24 | 23.6 | 0.62 | 0.912 |
| 0.206 | 5.781e-03 | 0.1% | 0.73 | 6.638e-03 | 0.30 | 0.0077 | 12 | 24 | 23.6 | 0.61 | 0.903 |
| 0.321 | 7.263e-03 | 0.1% | -0.01 | 7.178e-03 | -0.11 | 0.0071 | 12 | 24 | 23.6 | 0.61 | 0.900 |
| 0.5 | 5.730e-03 | 0.1% | -0.53 | 6.020e-03 | -0.40 | 0.0064 | 12 | 24 | 23.1 | 0.64 | 0.905 |

**paper** (n = 500,000 sequences per eps)

| eps | ΔL_tok | ±SE | d ln ΔL/d ln eps | s_1 (cluster mean) | d ln s_1/d ln eps | s_1²/ΔL | n_top | modes 95% | PR | pairwise share | tr C_χ/2ΔL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 4.162e-10 | 0.0% | 1.99 | 1.401e-06 | 1.00 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.00156 | 1.009e-09 | 0.0% | 1.99 | 2.181e-06 | 1.00 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.00243 | 2.441e-09 | 0.0% | 1.99 | 3.393e-06 | 0.99 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.00379 | 5.895e-09 | 0.0% | 1.98 | 5.271e-06 | 0.99 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.0059 | 1.418e-08 | 0.0% | 1.97 | 8.175e-06 | 0.99 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.0092 | 3.395e-08 | 0.0% | 1.96 | 1.264e-05 | 0.98 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.0143 | 8.057e-08 | 0.0% | 1.93 | 1.947e-05 | 0.97 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.0224 | 1.887e-07 | 0.0% | 1.89 | 2.978e-05 | 0.95 | 0.0050 | 18 | 18 | 18.3 | 0.70 | 1.000 |
| 0.0349 | 4.328e-07 | 0.0% | 1.83 | 4.506e-05 | 0.92 | 0.0050 | 18 | 18 | 18.2 | 0.71 | 0.999 |
| 0.0543 | 9.594e-07 | 0.0% | 1.73 | 6.698e-05 | 0.87 | 0.0051 | 18 | 18 | 18.2 | 0.71 | 0.999 |
| 0.0847 | 2.015e-06 | 0.0% | 1.57 | 1.013e-04 | 0.80 | 0.0051 | 12 | 18 | 18.1 | 0.72 | 0.998 |
| 0.132 | 3.875e-06 | 0.0% | 1.30 | 1.414e-04 | 0.67 | 0.0052 | 12 | 18 | 17.9 | 0.74 | 0.998 |
| 0.206 | 6.398e-06 | 0.0% | 0.81 | 1.834e-04 | 0.43 | 0.0053 | 12 | 17 | 17.6 | 0.76 | 0.997 |
| 0.321 | 7.932e-06 | 0.0% | -0.25 | 2.073e-04 | -0.08 | 0.0054 | 12 | 17 | 16.9 | 0.80 | 0.996 |
| 0.5 | 5.146e-06 | 0.0% | -0.97 | 1.707e-04 | -0.44 | 0.0057 | 12 | 17 | 15.3 | 0.87 | 0.997 |

### Answers to the Phase 1 questions

- **Perturbative range.** ΔL ∝ eps² holds at small eps, with the local exponent falling slowly from 2.
  Sharp: 1.96 at 1e-3, 1.9 at 3e-3, 1.8 at 7.5e-3, 1.6 at 0.02, 1.0 at 0.13. Paper: ≥ 1.9 up to 0.02,
  1.7 at 0.05, 1.3 at 0.13. ΔL peaks near eps ≈ 0.3 and **decreases** towards 0.5 in both settings, so the
  paper's large-eps points (0.3, 0.5) are far outside the perturbative regime. There the gap is no longer
  monotone in eps. This explains the paper-setting gaps quoted in the README (3e-6 at 0.1, 7.9e-6 at
  0.32): their local exponent is below 1.
- **s_1² ∝ ΔL?** Yes, to leading order. s_1²/ΔL is constant (sharp 0.0093, paper 0.0050) for eps ≤ 0.01
  and drifts by about −30% (sharp) and +14% (paper) by eps = 0.5. Over the proposed grid it changes by less
  than 3%, so the slope against ΔL and the slope against s_1² are interchangeable there: −0.5 against ΔL
  ⇔ −1 against s_1.
- **Number of escape modes.** The spectrum of C is not dominated by a single mode. It splits by
  interaction order: in the sharp setting the 26 non-trivial eigenvalues form a near-degenerate cluster of
  **12 pairwise-interaction modes** (3 factor pairs × 2 × 2 directions; ~65% of tr C), then 6
  single-factor modes at ~0.48 λ₁ and 8 three-factor modes at ~0.43 λ₁. The degeneracy comes from the
  permutation symmetry of three identical factors and the Mess3 symmetry. The paper setting has the same
  12-fold cluster, with the 6 single-factor modes almost degenerate with it (0.83 λ₁) and the three-factor
  modes negligible (1%). **Across eps, the mode structure is essentially constant in the sharp setting:**
  n_top = 12, 95% count = 24, PR 22.7–23.6, pairwise share 0.65–0.62. In the paper setting it is constant
  up to eps ≈ 0.1. Beyond that the single-factor modes drop out of the leading cluster (n_top 18 → 12) and
  the pairwise share rises to 0.87 at eps 0.5. So over the proposed grid there is no sign that the number
  of escape directions, and therefore Δλ, changes with eps. That keeps the free-energy prediction at its
  simple form.
  - Consequence for the model: mode-by-mode learning predicts that the 12 degenerate pairwise modes are
    learned together, i.e. a jump of up to ~12 dimensions at once rather than one at a time. The
    `final_n95_vs_modes` plot checks this. n95 measures the residual stream, not the logit space, so the
    comparison is qualitative.
- **Fisher check.** tr C_χ / 2ΔL → 1 as eps → 0 (sharp 0.997, paper 1.000 at 1e-3). It deviates by
  1.5% at eps 0.0075 and 3% at 0.02 in the sharp setting.

### Proposal (STOP point 1)

- **Factor setting: sharp** (x 0.05, alpha 0.85). At equal eps its gap is ~2700× larger than the paper
  setting's (2.8e-3 against 1e-6 at eps 0.1). In the perturbative range the paper setting's gaps are
  ≤ 1e-7 nats/token, which is too small to resolve in float32 and too small to give an escape within a
  feasible budget.
- **eps grid: 8 log-spaced values 0.002, 0.00278, 0.00386, 0.00537, 0.00746, 0.0104, 0.0144, 0.02.** ΔL_tok
  runs from 4.4e-6 to 2.8e-4 (1.8 decades) with local exponent 1.94 → 1.6. This is near-perturbative
  throughout, and s_1²/ΔL and the mode structure are constant across it. Moving the grid down would
  improve perturbativity but bring ΔL close to the float32 noise floor and push onsets out by ∝ 1/ΔL under
  the free-energy hypothesis. The pilot runs both ends to check this.
- **Main risk:** at eps 0.002 the entry criterion KL(factored ‖ model) < 0.5·gap means KL < 2.2e-6
  nats/token, which float32 may not reach. `bsg.scaling` then falls back to the closest approach as entry
  (`entry_fallback = 1`), and the pilot shows whether this happens.

## Code added

- [bsg/theory.py](../../bsg/theory.py): plateau quantities, interaction-order decomposition, plots.
- [bsg/scaling.py](../../bsg/scaling.py): time definitions, censoring, theory join, bootstrap fits, plots,
  `plan` (budgets) and `pick_lr` (SGD scan).
- `bsg/train.py`: `eval.save_weights_per_decade` (default `None` keeps the previous behaviour: weights at every
  checkpoint); `done.json` additionally reports `eval_seconds` and `train_seconds_per_step`.
- `bsg/sweep.py`: optional `cases` list, `--keep-going`, `--set`. Existing sweep files expand exactly as before.
- [scripts/noise_scaling.py](../../scripts/noise_scaling.py): the stage runner above.
- Configs: [noise_scaling.yaml](../../configs/noise_scaling.yaml) and the four `noise_scaling_*` sweeps.
