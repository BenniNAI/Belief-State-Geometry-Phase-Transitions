# The paper's 5-factor noise experiment at eps 0.5 and 0.02

Shai et al. (2026), *Transformers learn factored representations*, Sec. 4.3 / App. C.4 / D.5:
three Mess3 factors (x 0.15, alpha 0.6) and two Bloch Walk GHMMs (alpha 1, beta 3), 432 joint
tokens, 243 joint states, behind the noisy channel of Eq. 33: with probability eps the joint token
is replaced by a uniformly random other token. The hidden dynamics follow the clean tokens, so for
eps > 0 the Bayes belief is entangled across factors and a factored representation costs loss.

This is a real test of that claim. The paper's code (Astera-org/factored-reps) samples a different
noisy process: it blurs only the emitted token and keeps updating clean per-factor beliefs on the
noisy token, so its beliefs always factorise and factoring costs nothing there.

## Setup

[configs/paper5_noise.yaml](../../configs/paper5_noise.yaml), sweep
[configs/sweeps/paper5_noise.yaml](../../configs/sweeps/paper5_noise.yaml). Model as in the paper's
code: 4 layers, 3 heads, d_model 120, d_mlp 480, ReLU, pre-LayerNorm, learned positions, context 8 +
BOS, weights N(0, 0.073) (TransformerLens default), Adam 5e-4, no weight decay.

Deviations from the paper: batch 5000 (paper 25000), constant learning rate (their code multiplies
it by 0.7 after 10k steps without improvement), 2 seeds per eps.

| | eps 0.5 | eps 0.02 |
|---|---|---|
| steps (budget, no early stop triggered) | 250k | 400k |
| plateau gap KL(bayes ‖ factored), nats/token | 1.20e-4 | 5.6e-5 |
| GPU, time per step, peak memory | RTX 5070 laptop, 0.197 s, 4.2 GB | same |
| wall time | 13.8 h | 22.0 h |

Files per run (`0.5/`, `0.02/`): `config.yaml`, `done.json`, `metrics.csv`, `reference.json`,
`train_log.csv`, `per_position.npz`, `curves.png`. Weights and probe snapshots stayed on the GPU
machine. Both configs contain a stray `train_steps: 50000` key (a mistyped override, ignored; the
config loader now rejects such keys).

## Results

![eps 0.5](0.5/curves.png)
![eps 0.02](0.02/curves.png)

Numbers below from [scripts/paper5_summary.py](../../scripts/paper5_summary.py); seed 0 / seed 1.

| | eps 0.5 | eps 0.02 |
|---|---|---|
| final excess loss KL(bayes ‖ model) | 1.38e-4 / 1.35e-4 (1.1x gap) | 3.5e-4 / 3.9e-4 (6-7x gap) |
| final KL(factored ‖ model) | 2.1e-4 / 2.0e-4 | 3.7e-4 / 4.0e-4 |
| KL to `bayes` stays below KL to `factored` from step | 50k / 37k | 253k / 225k |
| n95, final layer | 3-5 at ~1.7k, ~10 at 5k, then rising to 39 / 41 | ~10 throughout |
| probe R², `factors` (concat / final layer) | 0.99 / 0.99 | 1.00 / 1.00 |
| probe R², `belief` (concat / final layer) | 0.82 / 0.72 | 0.42 / 0.37 (max 0.54 near 3k) |

### 1. Both runs factor early

After a phase in which the model predicts like the `unigram` predictor (steps ~50-1000 at eps 0.5,
~50-300 at eps 0.02), it learns all five factors within ~1-5k (eps 0.5) and ~0.3-1.5k (eps 0.02)
steps. n95 at the final layer first collapses to 3-5 (only some factors represented), then settles
at ~10 = 5 factors x 2 dimensions. The pairwise subspace overlaps of the factors spike while the
subspaces form and then go to ~0 (orthogonal), and the `factors` probe reaches R² ≥ 0.99. This is
the paper's early-factoring result, here under Eq. 33 noise.

### 2. Then the model moves towards Bayes, faster at larger eps

[scripts/paper5_toward_bayes.py](../../scripts/paper5_toward_bayes.py) estimates how far the model
has moved from the factored predictor towards Bayes. Writing the model as m = f + δ and Bayes as
b = f + Δ, and treating each KL as half a squared Fisher distance,

    fraction = (gap − (KL(b‖m) − KL(f‖m))) / (2 gap),    other = KL(b‖m) − (1 − fraction)² gap

where `fraction` is the projection of δ on Δ (0 = factored, 1 = full entangled correction) and
`other` is the remaining error orthogonal to it.

The fraction is in fact exact: from the definitions of the three KLs,

    fraction = Σ_x (b − f)(x) · (log m − log f)(x) / (2 KL(b‖f))    (averaged over contexts),

how far the model's log-probabilities move away from `factored` in the direction in which Bayes
does. Only reading it as a projection between 0 and 1, and `other` as a non-negative orthogonal
error, needs small KLs (other error at most a few times the gap): only the later checkpoints are
read that way.

Negative values early on are real, not approximation error. They mean the model is on the far side
of `factored` from Bayes: where Bayes puts more probability than `factored`, the model puts less.
Early in training the model predicts like `unigram`, whose exact fraction is −0.47 (2B), −0.43
(1M+2B), −0.34 (5M), −0.41 (3M+2B) at eps 0.5 and −0.25 at eps 0.02, matching the flat early
stretches in the figure under stage 2. The factored filter discards the cross-factor correlations
that the noise creates, so `factored` is flatter than Bayes; part of the entangled correction
continues the sharpening from `unigram` to `factored`, and a flatter predictor lies behind
`factored` along it. That `unigram`, ~50x the gap away from both, sits at only about −0.4 shows
that the correction is mostly not along that direction.

| step | 20k | 50k | 100k | 200k | 250k | 400k |
|---|---|---|---|---|---|---|
| eps 0.5, fraction | 0.15 / 0.15 | 0.53 / 0.54 | 0.60 / 0.62 | 0.77 / 0.75 | 0.79 / 0.77 | - |
| eps 0.02, fraction | -0.10 / -0.12 | 0.14 / 0.17 | 0.28 / 0.33 | 0.42 / 0.47 | 0.54 / 0.53 | 0.61 / 0.55 |
| eps 0.5, other error | 4.2e-4 | 2.4e-4 | 1.7e-4 | 1.4e-4 | 1.3e-4 | - |
| eps 0.02, other error | 2.3e-3 | 1.1e-3 | 7.5e-4 | 5.0e-4 | 4.5e-4 | 3.6e-4 |

(other error: mean of the two seeds.) Halfway takes ~45k steps at eps 0.5 and ~230k at eps 0.02:
about 5x longer for a 2.1x smaller gap. The two seeds agree to within 0.06.

### 3. It is still converging: no loss plateau at `factored`

The orthogonal error, which is fitting error that has nothing to do with the factored/Bayes
difference, is about the size of the whole gap at the end of the eps 0.5 run and ~6x the gap at
eps 0.02. So the model learns the entangled correction while it is still converging and never sits
on a factored loss plateau, as in the Mess3 pilots ([../noise_scaling/README.md](../noise_scaling/README.md)).
For the same reason `bsg.summarize` finds no plateau entry (KL to `factored` never falls below half
the gap). In loss, neither run beats the factored predictor: final excess 1.1x the gap (eps 0.5).

### 4. What n95 and the `belief` probe can and cannot show

[scripts/paper5_ceiling.py](../../scripts/paper5_ceiling.py) computes how much of the joint belief a
factored representation can explain linearly (exact beliefs on a fresh evaluation set of the runs'
size, 8192 sequences; held-out R² as for the probes):

| features regressed on | eps 0.5 | eps 0.02 |
|---|---|---|
| 15 factored-filter beliefs (perfect factored representation) | 0.37 | 0.26 |
| + all pairwise products of factors | 0.72 | 0.65 |
| full 243-dim product of factored beliefs (all a factored model holds) | 0.94 | 0.999 |
| check: factored-filter beliefs vs true marginals | 0.995 | 0.9997 |

- The entangled part of the joint belief is ~6% of its variance at eps 0.5 and 0.08% at eps 0.02.
- At eps 0.02 it is far too small to move n95 or the `belief` R², so n95 ≈ 10 throughout is expected
  even though the KLs show the model learning it. The `belief` R² (0.54 → 0.42) is within what a
  factored model with nonlinear features can reach.
- At eps 0.5 the model's `belief` R² (0.82 concat) exceeds the pairwise ceiling, so its layers carry
  higher-order products of factor beliefs; R² alone cannot say whether it also holds the entangled
  part. n95 rising from 10 to ~40 coincides with the move towards Bayes, but without an eps = 0
  control part of that rise may be structure other than belief state.

## Conclusions

- Early factoring under Eq. 33 noise: confirmed at both eps (geometry: n95 ≈ 10, orthogonal factor
  subspaces, factor R² ≥ 0.99).
- Afterwards the model learns a growing part of the entangled correction, ~0.78 of it at eps 0.5
  (250k) and ~0.58 at eps 0.02 (400k), with no loss plateau in between: the departure from the
  factored solution starts while fitting error still dominates.
- The KL-based fraction is the most direct measure here; n95 and the `belief` probe are dominated
  by variance that a factored model with nonlinear features also produces.

Open: an eps = 0 control for the 5-factor process (n95 and `belief` R² without any entanglement to
learn; the 2B version is in the gap sweep below), e.g.
`python -m bsg.train configs/paper5_noise.yaml --name paper5_noise/eps0 --set process.noise=0`
(the factor-wise sampler also works without noise).

## Next: what do the Bloch Walks contribute?

Exact factored gaps (nats/token; Mess3 with the paper's parameters, ctx 8 + BOS, 4096 sequences):

| factors | tokens | gap eps 0.02 | gap eps 0.5 | unigram KL at eps 0 |
|---|---|---|---|---|
| 3 Mess3 | 27 | 1.5e-7 | 5.2e-6 | 0.025 |
| 5 Mess3 | 243 | 4.9e-7 | 1.9e-5 | 0.041 |
| 1 Mess3 + 2 Bloch | 48 | 5.2e-5 | 7.2e-5 | 0.126 |
| 3 Mess3 + 2 Bloch | 432 | 5.5e-5 | 1.2e-4 | 0.143 |
| 2 Bloch | 16 | 5.6e-5 | 4.6e-5 | 0.118 |

The gap comes almost entirely from the Bloch Walks, which are far more predictable than Mess3 with
the paper's parameters (nearly uniform tokens). Sharp Mess3 (x 0.05, alpha 0.85) gives a larger gap
still (2.8e-4 for three factors at eps 0.02), so what matters is factor predictability, not the
Bloch Walk as such. The length of the early `unigram` plateau (until ~20-30 steps for 3 Mess3 at
eps 0, ~1.5k for this run at eps 0.5) is confounded with factor count, vocabulary, eps and model
settings. Two sweeps, same model and eps 0.5:

- [paper5_factors_plateau](../../configs/sweeps/paper5_factors_plateau.yaml): 3M and 5M at 20k
  steps. With this run (3M+2B) and the first 20k steps of the 1M+2B escape run, this completes the
  2x2 that separates Bloch Walks, factor count and total signal as causes of the early plateau.
  ~1 h per run.
- [paper5_factors_escape](../../configs/sweeps/paper5_factors_escape.yaml): 2B and 1M+2B at 100k
  steps. Compares the movement towards Bayes with this run's. ≤ 6 h per run.

```
python -m bsg.sweep configs/sweeps/paper5_factors_plateau.yaml --keep-going
python -m bsg.sweep configs/sweeps/paper5_factors_escape.yaml --keep-going
```

### Stage 1 results: the early plateau grows with the number of factors

Runs in [plateau/3M](plateau/3M) and [plateau/5M](plateau/5M) (20k steps, ~1.1 h each), compared
with the first 20k steps of the 3M+2B run. U = KL(bayes ‖ unigram), the loss of predicting token
frequencies only; KLs below are KL(ref ‖ model) in units of U, seed 0 (seed 1 agrees within a few
hundred steps).

| | 3M | 5M | 3M+2B |
|---|---|---|---|
| tokens / U (nats/token) | 27 / 1.4e-3 | 243 / 2.8e-3 | 432 / 6.1e-3 |
| near `unigram` (KL to it ≤ 0.5 U) | never (min 0.55 U at ~100) | ~60-2k (0.3-0.5 U) | ~60-1.7k (0.2-0.4 U) |
| KL to Bayes on the plateau | falls steadily, 1.3 → 0.76 by 300 | flat at 1.3-1.4 | flat at 1.2-1.3 |
| KL to Bayes < 0.5 U (seeds 0 / 1) | 1.0k / 1.5k | 2.9k / 3.0k | 3.7k / 4.0k |
| factor R² > 0.95 (concat) | ~370 | ~3.1k | ~8.9k |
| order in which factors are learned | all together | all together, 1.6-3k | Bloch Walks ~1.7k, Mess3 3-5k |
| n95 at 20k (factored: 2 per factor) | 7 | 11 | 13 |
| KL to Bayes at 20k / factored gap | 25x | 12x | 3.7x |

- 5M has a plateau as long as 3M+2B's, and 3M has essentially none. Of the stage 1 predictions,
  "number of factors / tokens" fits; "Bloch Walks" (5M short) and "little total signal"
  (3M longest) do not. Bloch Walks are not needed for the plateau.
- With Bloch Walks present they are learned first: in 3M+2B, factor R² of the two Bloch Walks
  reaches ~0.8 by 2k while the Mess3 factors are still at ~0.4. That is the n95 dip to 3-5 at
  ~1.5-3k in the 3M+2B run (only the Bloch subspaces formed). 5M learns all five together and n95
  goes straight to ~10. So the Bloch Walks shape how the plateau ends (more signal per factor,
  learned first), not whether there is one.
- Factor count and vocabulary size are still confounded (3 factors/27 tokens vs 5/243 and 5/432).
  The 1M+2B escape run (3 factors, 48 tokens) separates them only weakly; a cleaner test would be
  5 factors with a small vocabulary, which Mess3 and Bloch Walks cannot give (vocab ≥ 3 per factor).
- At 20k no run is near its factored gap yet (3M 25x, 5M 12x), so stage 1 says nothing about the
  later move towards Bayes; that is stage 2.

The 1M+2B cell, from the first steps of its stage 2 run (and 2B for comparison): near `unigram`
only at ~60-200 steps (KL to it 0.2 U), KL to Bayes < 0.5 U by ~420; 2B leaves by ~200-350. In
steps to KL to Bayes < 0.5 U: 2B ~0.3k, 1M+2B ~0.4k, 3M ~1-1.5k (no plateau, slow descent),
5M ~3k, 3M+2B ~4k. Only the 5-factor processes have a plateau of more than a few hundred steps.

### Stage 2 results: fewer factors, faster and further towards Bayes

Runs in [escape/2B](escape/2B) and [escape/1M+2B](escape/1M+2B) (100k steps, ~5.4 h each),
compared with the 3M+2B run. From [scripts/paper5_toward_bayes.py](../../scripts/paper5_toward_bayes.py)
and [scripts/paper5_summary.py](../../scripts/paper5_summary.py); seed 0 / seed 1.

| | 2B | 1M+2B | 3M+2B |
|---|---|---|---|
| factored gap (nats/token) | 4.6e-5 | 7.2e-5 | 1.2e-4 |
| KL to Bayes stays below KL to `factored` from | 11k / 8k | 19k / 19k | 50k / 37k |
| fraction towards Bayes at 10k | 0.60 / 0.55 | 0.33 / 0.36 | -0.16 / -0.19 |
| at 20k | 0.67 / 0.59 | 0.51 / 0.57 | 0.15 / 0.15 |
| at 50k | 0.83 / 0.78 | 0.73 / 0.69 | 0.53 / 0.54 |
| at 100k | 0.85 / 0.84 | 0.78 / 0.79 | 0.60 / 0.62 |
| other (orthogonal) error at 100k | 4.0e-5 | 7.6e-5 | 1.7e-4 |
| final excess loss / gap | 0.91 / 0.89 | 1.00 / 1.20 | 1.6 (100k), 1.1 (250k) |
| n95 final layer: once factored → final | 12 → 19 | 10 → 25 | ~10 → 39 |
| probe R² `factors` / `belief` (concat) | 0.995 / 0.991 | 0.994 / 0.976 | 0.99 / 0.82 (250k) |

![fraction towards Bayes and other error, all runs](toward_bayes.png)

Fraction (left) and orthogonal error (right) for every run so far, mean of the two seeds. The
fraction is drawn bold only where the orthogonal error is below 5x the run's gap (dashed lines on
the right). Elsewhere the fraction is still exact but no longer a clean position between
`factored` and Bayes; 3M, 5M and eps 0.02 never get there. The flat negative stretches early on
are the model predicting like `unigram` (see section 2), and the flat stretch of the orthogonal
error up to ~1-3k steps in 5M and 3M+2B (eps 0.5) is the same early plateau of stage 1. Dots mark
where the orthogonal error falls below 2.75e-4 nats/token for good (grey dotted line on the right;
hollow where the fraction there is not in the small-KL regime): the three Bloch Walk runs at eps
0.5 cross it near halfway (fraction 0.54, 0.58, 0.48 at ~11k, ~22k, ~40k). Their gaps also differ,
so "a few times the gap" fits these three runs as well as a fixed level does. 3M and 5M cross it
too, but their gaps are 15-50x smaller than that level, so their fraction there says nothing.

- The Mess3 factors are not passengers. Each added Mess3 factor delays the move towards Bayes:
  halfway at ~8k (2B), ~19k (1M+2B), ~45k (3M+2B). Their own share of the gap is small (3M alone
  5.2e-6), but they add fitting load: the orthogonal error falls more slowly with more factors.
  Halfway is reached at a similar orthogonal error in all three runs (~2.5-3e-4 nats/token),
  consistent with the entangled correction being learned once the remaining fitting error is
  small enough, not at a fixed step count. Their gaps differ by only 2.6x, too little to tell a
  fixed level from one that grows with the gap; the gap and beta sweeps below show it grows nearly
  in proportion to the gap (halfway at ~3-6x the gap).
- 2B is the first run whose loss beats the factored predictor (excess 0.9x the gap, both seeds);
  1M+2B reaches the gap at 100k. Neither shows a loss plateau at `factored`: as in the 3M+2B run,
  the move towards Bayes starts while the orthogonal error is still several times the gap.
- n95 rises towards the end in all three runs, to 19 in 2B, whose joint belief has only 8
  dimensions. The 2B eps = 0 control below shows no such rise (13 → 14), so the late growth comes
  with learning the entangled correction; the KL-based fraction remains the measure to use.
- Together with stage 1: the number of factors sets both the length of the early plateau and the
  speed of the later move towards Bayes. The Bloch Walks set the size of the gap (the Mess3
  factors with the paper's parameters are nearly unpredictable) and are learned first.

## Gap sweep: the escape starts at a multiple of the gap, not at a fixed error

[configs/sweeps/paper5_2B_gap.yaml](../../configs/sweeps/paper5_2B_gap.yaml): two Bloch Walks, same
model, gap varied ~50x via eps and beta, plus an eps = 0 control; 50k steps, 2 seeds, ~2.3 h per
run. A fixed level (~2.75e-4) predicts a loss plateau at `factored` for the large-gap runs; a level
proportional to the gap predicts an early escape. Results in [gap/](gap).

| | 2B eps 0.5 (escape/2B) | b3 eps 0.2 | b2 eps 0.2 | b1.5 eps 0.2 | b3 eps 0 |
|---|---|---|---|---|---|
| gap (nats/token) | 4.6e-5 | 2.2e-4 | 9.5e-4 | 2.1e-3 | 0 |
| unigram KL | 3.2e-3 | 3.3e-2 | 9.1e-2 | 1.5e-1 | 1.2e-1 |
| fraction first > 0.5 (= bayes closer) | 7.9k | 14k | 1.6k | ~110 | - |
| other error there | 2.5e-4 | 6.3e-4 | 3.0e-3 | 1.9e-2 | - |
| ... / gap | 5.4x | 2.9x | 3.1x | 8.8x (not reliable) | - |
| fraction at 50k (seeds) | 0.83 / 0.78 | 0.69 / 0.72 | 0.88 / 0.89 | 0.95 / 0.95 | - |
| KL_b at 50k / gap | 1.6 | 1.7 | 0.41 | 0.21 | (KL_b 5.0e-4) |
| n95 (last layer) min after 1k → 50k | 12 → 15 (19 at 100k) | 18 → 30 | 19 → 25 | 16 → 17 | 12.5 → 14 |
| R² factors / belief (last layer, final) | 0.99 / 0.99 | 0.99 / 0.98 | 1.00 / 0.99 | 1.00 / 1.00 | 0.99 / 0.59 |

![fraction towards Bayes and other error, gap sweep](gap/toward_bayes.png)

Same plot as above for the four runs with a gap; dots mark where the fraction first passes 0.5.

- The halfway level is not fixed. The orthogonal error at halfway spans 75x (2.5e-4 to 1.9e-2)
  while the gap spans 46x; relative to the gap it stays at ~3-6x (b1.5 crosses at ~110 steps, before
  the fraction is in the small-KL regime; by 500 steps it is at 0.64 with the error at 2.8x the gap).
  A fixed 2.5e-4 would have kept b2 and b1.5 at `factored` until their orthogonal error was far
  below their gap; instead they passed halfway at 10x and 75x that level. So the model starts
  learning the entangled correction once it is a sizable share of what is left to fit. None of the
  large-gap runs fits below its gap first: there is no loss plateau at `factored`.
- With these runs alone the scaling looked less than proportional: within eps 0.5 the ratio fell
  from 5.4x (2B) to 4.4x (1M+2B) and 2x (3M+2B), whose halfway errors are all ~2.5-3e-4. The beta
  sweep below, at a single noise level and without Mess3 factors, shows it is close to proportional
  (slope 0.86) and 3M+2B is the outlier.
- What sets the escape step is how fast the orthogonal error falls, not the gap alone. The three
  eps 0.2 runs have nearly the same orthogonal error curve (right panel, independent of beta), so
  each crosses ~3x its own gap at a different step: ~110, 1.6k, 14k. b3 at eps 0.2 escapes later than
  2B at eps 0.5 despite a 5x larger gap, because the less noisy process leaves ~10x more to fit
  (unigram KL 3.3e-2 vs 3.2e-3) and its orthogonal error stays 3-5x higher throughout.
- All eps 0.2 runs and the eps 0 control end at a similar KL to Bayes (3-5e-4 at 50k), so the
  larger the gap, the further below it the model gets (0.2x the gap for b1.5).
- eps 0 control: with nothing entangled to learn, n95 falls to ~13 and stays (no late rise), and the
  last-layer `belief` R² is only 0.59 (0.85 over all layers) while the factors are at 0.99. Without
  noise the log next-token probability is a sum over factors, so a linear readout of factor beliefs
  suffices and the products that make up the joint belief are never needed. With noise the
  prediction needs those products, and every noisy 2B run represents the joint belief at R² ≥ 0.98.
- The late n95 rise comes with the entangled correction: largest (18 → 30) in b3 eps 0.2, which
  is still moving towards Bayes at 50k, small (16 → 17) in b1.5, which got there early, and absent
  at eps 0.

## Beta sweep at eps 0.5: the halfway error is nearly proportional to the gap

[configs/sweeps/paper5_2B_beta_eps0.5.yaml](../../configs/sweeps/paper5_2B_beta_eps0.5.yaml): two
Bloch Walks at eps 0.5, only beta changes. With escape/2B (beta 3) the gap spans ~30x at a fixed
noise level and fixed factors, without the eps and Mess3 confounds above. 20k steps (constant lr,
no warm-up, so these compare directly with the first 20k steps of escape/2B), 2 seeds, ~55 min
per run compiled. Results in [beta_eps0.5/](beta_eps0.5).

| beta | 3 (escape/2B) | 2.5 | 2 | 1.5 | 1.25 |
|---|---|---|---|---|---|
| gap (nats/token) | 4.6e-5 | 1.2e-4 | 3.4e-4 | 9.2e-4 | 1.35e-3 |
| unigram KL | 3.2e-3 | 5.6e-3 | 1.0e-2 | 1.9e-2 | 2.5e-2 |
| fraction first > 0.5 (= bayes closer) | 7.9k | 2.4k | 270 | 130 | 90 |
| other error there | 2.5e-4 | 7.3e-4 | 1.8e-3 | 3.3e-3 | 5.1e-3 |
| ... / gap | 5.4x | 5.9x | 5.2x | 3.6x | 3.7x |
| fraction at 20k (seeds) | 0.67 / 0.59 | 0.76 / 0.76 | 0.87 / 0.88 | 0.94 / 0.93 | 0.96 / 0.95 |
| KL_b at 20k / gap | 4.3 | 1.5 | 0.69 | 0.30 | 0.23 |
| n95 (last layer) min after 1k → 20k | 11.5 → 12.5 | 13.5 → 14.5 | 14.5 → 16.5 | 14.5 → 16 | 13 → 15 |
| R² factors / belief (last layer, 20k) | - | 0.99 / 0.98 | 0.99 / 0.99 | 0.99 / 0.99 | 0.99 / 0.99 |

![fraction towards Bayes and other error, beta sweep at eps 0.5](beta_eps0.5/toward_bayes.png)

![fraction against absolute and relative orthogonal error, all runs with a reliable halfway point](collapse.png)

The second figure drops time: each run's fraction against its orthogonal error, absolute (left) and
divided by the run's gap (right). Training runs from left to right.

- Relative to the gap, the curves collapse. On the left the ten runs pass halfway over a ~75x
  range of orthogonal error; on the right the seven 2B runs (both noise levels, beta 1.25-3) and 1M+2B lie
  on one band and pass halfway at 3-6x their gap. A log-log fit of halfway error against gap over
  the seven 2B runs gives a slope of 0.86 (1 = proportional, 0 = fixed level). The ratio drifts
  down only slightly, from ~5.5x for the small gaps to ~3.7x for the largest ones. Those cross
  within the first ~100-300 steps, where checkpoints are sparse and the fraction rises fast, so
  part of that drift may be resolution.
- So the eps 0.5 coincidence (2B, 1M+2B and 3M+2B all at ~2.5-3e-4) was a narrow gap range, as
  suspected, not a fixed level. 3M+2B is the one outlier: it needs to get to ~2x its gap. Its gap
  (1.2e-4) is 2.6x that of 2B, though the extra Mess3 factors are almost unpredictable on their own;
  measured against the 2B gap (4.6e-5) its halfway point would be at ~5.7x, on the shared band. A
  likely reading is that the part of the gap the Mess3 factors add is learned later than the Bloch
  part, but these runs do not test that.
- Again the orthogonal error curves barely depend on beta (right panel of the first figure): the
  gap sets when the model escapes, not how fast it fits the rest.
- n95 stays at 12-17 through 20k in every run, and the joint belief R² is ≥ 0.98, as in the eps 0.2
  runs.

Together with the gap sweep: the model starts learning the entangled correction once the rest of
its error is a few times (~3-6x) that correction's size, close to proportionally across a ~50x
range of gaps and two noise levels. No run sits on a loss plateau at `factored`.

## Reproduce

Training (GPU, ~36 h for both): `python -m bsg.sweep configs/sweeps/paper5_noise.yaml --keep-going`
(add `--set train.grad_accum=2` below ~6 GB).

Analysis (CPU, seconds; defaults to the runs in this folder, or pass run directories):

```
python -m bsg.plot curves docs/5-factor/0.5
python scripts/paper5_summary.py
python scripts/paper5_toward_bayes.py      # --all for every checkpoint
python scripts/paper5_toward_bayes.py --plot docs/5-factor/toward_bayes.png   # all runs here
python scripts/paper5_toward_bayes.py --plot docs/5-factor/gap/toward_bayes.png --halfway docs/5-factor/escape/2B docs/5-factor/gap/b3_eps0.2 docs/5-factor/gap/b2_eps0.2 docs/5-factor/gap/b1.5_eps0.2
python scripts/paper5_toward_bayes.py --plot docs/5-factor/beta_eps0.5/toward_bayes.png --halfway docs/5-factor/escape/2B docs/5-factor/beta_eps0.5/b2.5 docs/5-factor/beta_eps0.5/b2 docs/5-factor/beta_eps0.5/b1.5 docs/5-factor/beta_eps0.5/b1.25
python scripts/paper5_toward_bayes.py --collapse docs/5-factor/collapse.png
python scripts/paper5_ceiling.py 0.5 0.02
python scripts/paper5_loglinear.py --plot docs/5-factor/loglinear.png   # log-linear orders of the belief, no model (~30 min)
```

Log-linear probes of the saved checkpoints (GPU machine, needs `runs/` with weights): processes every
run exported here, writes `loglinear_probes.csv`, `loglinear_refs.json` and `loglinear_probes.png` to
the run folder and copies them into the matching folder here (matched by the run name in
`config.yaml`). Restartable; `--export-only` copies finished results again.

```
python scripts/paper5_loglinear_probes.py
```
