# PCA geometry and vary-one subspaces over training

Analogues of Figs. 2 and 12 of Shai et al. (2026), *Transformers learn factored representations*, and of
their vary-one analysis (App. H.1.1, Fig. 14d), for every run in this folder, at every weight checkpoint.
Script: [scripts/paper5_pca_geometry.py](../../scripts/paper5_pca_geometry.py). Per run folder:
`pca_geometry.png` (last checkpoint), `pca_geometry.gif` (over training, log time), `pca_spectra.npz`,
`pca_vary_one.npz`; across runs [pca_cev_grid.png](grids/pca_cev_grid.png) and
[pca_cev_grid.gif](grids/pca_cev_grid.gif).

All numbers are at the final layer (residual stream after the last block, before the final LayerNorm),
BOS position dropped, both seeds (members 0 / 1) unless stated.

![eps 0.5](0.5/pca_geometry.png)

## What is measured

- **(b) CEV, (c) n95.** Eigenvalues of the activation covariance at each weight checkpoint; n95 is the
  number of components for 95% of the variance. The red dashed references are the same quantities
  for the exact beliefs on the same rows: *Factored* = all factor marginals side by side (the
  direct-sum representation), *Joint* = the joint belief (tensor product).
- **Coordinates of the references.** n95 depends on the relative scale of each factor's coordinates.
  The references use the paper code's (fwh_core) coordinates, in which a Bloch Walk state is
  (1, a, b) / 3; this repo's `bloch_walk` uses (1 - a - b, a, b). Mess3 factors are the same in both.
  At eps 0.02 the paper code's coordinates give Factored 10 and Joint 136 (paper: 10 and 135); this
  repo's would give 8 and 94. Only the references and the plotted Bloch discs use the paper's
  coordinates; the log-linear analysis uses next-token probabilities and does not depend on them.
- **(a) geometry, three columns per factor.** Theory; an affine probe from all activation dimensions
  to the factor's belief (held-out rows); the vary-one regression below.
- **(f) KL to the reference predictors** (GIF only, so far only the 3 Mess3 + 2 Bloch runs, 0.02 and
  0.5). KL(ref || model) from `metrics.csv`, the `refs` panel of `curves.png` but for the member shown
  in the GIF (0) instead of the mean of both seeds; low = the model behaves like that predictor. A
  line and dots mark the step of the frame.
- **Vary-one (App. H.1.1).** For factor f: 256 configurations of the other factors' sub-token
  sequences, each with 32 sequences of factor f, combined into joint tokens. Activations are centred
  within each configuration and position, then PCA. The top 2 PCs are the factor's subspace; an
  affine regression from the eval-set activations projected onto them to the factor's belief gives
  the third column and its R². Repeated at every weight checkpoint (3 per decade of steps).
- **(d) vary-one n95, pooled and within.** *Pooled*: n95 of the centred activations over all 256
  configurations (what the 2 PCs come from). *Within*: n95 inside one configuration, median over the
  256. If a factor lives in one fixed plane, both are 2. If its plane turns with the other factors,
  pooled is much larger than within. If the factor alone spans many directions, within is large too.
- **Exact references in (d)** (red): the same two n95 for the exact beliefs on the same vary-one
  inputs. Exact factored is 2 / 2 in every run, also at eps 0.5: varying one factor barely moves the
  other factors' marginals. Exact joint, pooled / within: ~95 / 11 for 5 factors (74-77 / 11 for 5M),
  12-13 / 7 for 3M, 15 / 8 for 1M+2B, 6 / 5 for 2B.
- **(e) vary-one R²** of the regression from the 2 PCs.

## Results

### 1. CEV references: 10 is only the five-factor number

| run | factors | Factored | Joint |
|---|---|---|---|
| 0.02 | 3 Mess3 + 2 Bloch | 10 | 136 |
| plateau/5M | 5 Mess3 | 10 | 109 |
| 0.5 | 3 Mess3 + 2 Bloch | 9 | 117 |
| plateau/3M | 3 Mess3 | 6 | 17 |
| escape/1M+2B | 1 Mess3 + 2 Bloch | 6 | 18 |
| 2B runs (escape, gap, beta) | 2 Bloch | 4 | 7-8 |

Fewer factors cap Factored at 2 per factor. At eps 0.5 the smallest of the 10 directions carries
less than the 5% that n95 needs (9), presumably because the noise shrinks the spread of some factor
marginals more than others.

### 2. Early training: no signal, then a collapse

Before the first loss drop (n95 ~50-70, the spread of the random initialisation) the all-dimension
probe is at R² ~0.1 and vary-one at ~0: nothing has been learned yet, and the vary-one column shows
a dot (the regression predicts the mean). None of these runs passes through a learned joint
representation on the way.

At the collapse (n95 3-5) the Bloch Walks get their planes first (vary-one 3-6 / 3-4, R² 0.3-0.8).
The Mess3 factors are not represented yet (R² ~0): varying one moves the activations along many
directions that change with the other factors, pooled 61-63 / within 15 at step 436 (0.02),
49-55 / 10-11 at step 3153 (0.5). A short test run at eps 0 (3k steps on CPU, not kept here) showed
the same around its collapse (Mess3 pooled 22-47 / within 7-11), so this is how the representation
forms rather than an effect of the noise.

### 3. Late training: three regimes

Final checkpoint, vary-one n95 pooled / within (ranges over factors of that kind and both seeds),
with the exact joint reference for comparison (exact factored is 2 / 2 everywhere):

| run | eps | steps | n95 overall | Mess3 | Bloch Walks | exact joint | R² from 2 PCs |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.02 | 400k | 13 / 14 | 2 / 2 | 8-10 / 7-8 | 92-101 / 10-11 | 0.95-0.99 |
| plateau/5M | 0.5 | 20k | 10 / 11 | 3 / 3 | - | 74-77 / 11 | 0.80-0.97 |
| plateau/3M | 0.5 | 20k | 6 / 7 | 3-4 / 3 | - | 12-13 / 7 | 0.88-0.97 |
| gap/b3_eps0 | 0 | 50k | 15 / 16 | - | 9-11 / 8-10 | 6 / 5 | 0.98 |
| gap/b1.5_eps0.2 | 0.2 | 50k | 17 / 17 | - | 11-12 / 9 | 6 / 5 | 0.98-0.99 |
| gap/b2_eps0.2 | 0.2 | 50k | 24 / 24 | - | 15 / 12-13 | 6 / 5 | 0.98-0.99 |
| gap/b3_eps0.2 | 0.2 | 50k | 30 / 29 | - | 20-21 / 16-18 | 6 / 5 | 0.98 |
| beta_eps0.5 (b1.25-b2.5) | 0.5 | 20k | 14-16 | - | 10-12 / 8-10 | 6 / 5 | 0.92-0.98 |
| escape/2B | 0.5 | 100k | 18 / 19 | - | 12-14 / 11-12 | 6 / 5 | 0.87-0.95 |
| escape/1M+2B | 0.5 | 100k | 25 / 24 | 11 / 9 | 14 / 11-12 | 15 / 8 | 0.55-0.97 |
| 0.5 | 0.5 | 250k | 43 / 42 | 15-17 / 9-10 | 20-22 / 12-14 | 94-98 / 11 | 0.54-0.94 |

**Mess3 factors are factored, as in the paper.** At eps 0.02 each sits in exactly 2 dimensions,
pooled and within, the exact factored value. In the Mess3-only runs at eps 0.5 they keep one extra
direction (3 / 3).

**Bloch Walks sit in a higher-dimensional space of their own.** In every run they span 8-22
directions, with within close to pooled (within/pooled ~0.7-0.9). The subspace barely depends on the
other factors: the extra directions belong to the factor itself. This is also true at eps 0
(gap/b3_eps0: 9-11 / 8-10), so the noise does not cause it, and it is above the exact joint belief
(6 / 5), so no linear function of the belief, factored or joint, produces it. The belief itself is
still read linearly: the 2 largest vary-one directions give R² 0.9-0.99, the all-dimension probe
0.98-0.99. A linear copy of the belief plus further directions fits both. Those further directions
are not a thin tail: in the 2B runs the exact factored belief needs exactly 4 directions of the
final layer, but the activations' best 4 hold only 58-78% of the variance (72% at eps 0; from
`pca_spectra.npz`, last checkpoint). The extra variance is either a nonlinear function of the Bloch
Walk state or depends on the input history beyond the belief; the PCA does not tell these apart.
More noise makes it larger at the same beta: b3 goes from 9-11 at eps 0 to 20-21 at eps 0.2. This is what puts the overall n95 of the 2B runs (14-30) above their Joint reference (7-8),
and it goes with the late n95 rise in the gap sweep (b3 eps 0.2: 18 → 30, see
[README](README.md#gap-sweep-the-escape-starts-at-a-multiple-of-the-gap-not-at-a-fixed-error)).

**In 0.5 the planes turn with the other factors, and the turning grows.** This is the only run where
pooled clearly exceeds within: ~1.5-2x at every checkpoint once the factors are learned (from ~6k
steps), both seeds, all factors. Elsewhere the ratio is 1-1.4. What grows late is the size of both:

| step | n95 overall | Mess3 pooled / within | Bloch pooled / within |
|---|---|---|---|
| 6.3k | 10 / 11 | 9-10 / 6 | 11-12 / 7 |
| 13k | 12 / 13 | 5-8 / 3-4 | 7-9 / 6-7 |
| 28k | 17 / 19 | 8-9 / 5-6 | 12-16 / 7-9 |
| 59k | 30 / 32 | 10 / 7 | 18-20 / 11-12 |
| 118k | 36 / 36 | 11-12 / 8 | 19-21 / 12-13 |
| 250k | 43 / 42 | 15-17 / 9-10 | 20-22 / 12-14 |

The Mess3 factors never get down to 2 here (closest: 5-8 / 3-4 at 13k; 0.02 is at 3 / 3 by 9k).
From ~28k both numbers rise: within ends near the exact joint's (11), while pooled climbs from near
factored towards the joint's ~95 but is still far from it. Together with the README's finding that
0.5 gets closer to Bayes than to `factored` from ~37-50k steps with a rising n95, this reads as the
model gradually replacing the factored representation by a partly entangled one. plateau/5M at the
same eps (Mess3 only) stays at 3 / 3 through 20k, while 0.5 is already at 5-8 / 3-4 by 13k, so the
difference is not only training length.

### 4. The R² from 2 PCs is a weak indicator

It varies between seeds and checkpoints far more than the n95 does. At 250k in 0.5 it is 0.54-0.82
for seed 0 and 0.73-0.94 for seed 1, with the same n95; in escape/1M+2B 0.94-0.97 against 0.55-0.70.
The scatter in the third column of (a) shrinks towards the centre when it is low (the regression
falls back to the mean). Read the n95 in (d) for the comparison, and the scatter as an illustration.
The all-dimension probe is at R² 0.98-0.99 at the end of the runs (README tables; plateau/5M's GIF).

## Caveats

- The vary-one inputs are clean per-factor sequences combined into joint tokens, without the noisy
  channel (corrupting the joint token would vary every factor). At eps 0.5 about half of the
  training tokens are corrupted, so these inputs are atypical for the model, which may exaggerate
  the turning in 0.5.
- With two factors the diagnostic has little room: the exact joint is 6 / 5, so a turning plane
  could not push pooled far above within. In the 2B runs only the size of the vary-one n95 is
  informative, not the pooled/within ratio.
- Within-configuration n95 comes from 32 sequences x 7 positions = 224 points per configuration.
- Vary-one runs at weight checkpoints only (3 per decade); in the GIF the third column and (d)/(e)
  change only there (e.g. the collapse at step ~430 in 0.02 is not caught).

## Open questions

- What are the extra Bloch Walk directions? Candidates: nonlinear functions of the state such as
  log-probabilities (compare with the log-linear probes), a discrete code for the clusters of
  reachable states visible in the theory discs, or information about the history that the belief
  does not keep. Test: how much activation variance is a function of the exact belief (regression on
  flexible belief features, or nearest neighbours in belief space).
- Why do the Mess3 planes turn in 0.5 but not in plateau/5M at the same eps? The Bloch factors in
  0.5, or the longer training, or both.
- A vary-one variant that keeps the noisy channel, to remove the clean-input caveat.

## Reproduce

GPU machine, needs `runs/` with weight checkpoints and probe snapshots; processes every run exported
here and copies the results into the matching folder (matched by the run name in `config.yaml`):

```
python scripts/paper5_pca_geometry.py --force --gif     # spectra, vary-one at every checkpoint, figures
python scripts/paper5_pca_geometry.py --plot-only --gif # redraw; adds the exact vary-one references
                                                        # to an older pca_vary_one.npz (config only)
python scripts/paper5_pca_geometry.py --grid-only --gif # only the CEV grid (no torch needed)
python scripts/paper5_pca_geometry.py --add-kl          # only (f), added to the exported GIFs from
                                                        # metrics.csv (no torch, no runs/ needed)
```
