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
code: 4 layers, 3 heads, d_model 120, d_mlp 480, ReLU, pre-LayerNorm, learned positions, context 8
including BOS (each sequence has 8 tokens; the input is BOS, x_1..x_7, so a position has seen 0-7
tokens, and all 8 are predicted), weights N(0, 0.073) (TransformerLens default), Adam 5e-4, no weight decay.

Each of the 4 blocks adds two things to the residual stream (width 120, one vector per position):
causal attention, which moves information from earlier positions to later ones and is the only
part that does, and then an MLP that works on each position separately. "Layer i" in the probes is
the stream after block i (0 = token + position embeddings), before the final LayerNorm and the
unembedding.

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

Figures name each run by its factors, their parameters and ε (`bsg/labels.py`), not by its folder. Two runs
have the same process, 2 Bloch (α=1, β=3) at ε = 0.5: in the grids, `run 1` is `bloch_count/2B` and `run 2`
is `escape/2B`.

Each type of graph for all runs in this folder at once: [grids/](grids/), e.g. [excess loss](grids/loss.png),
[effective dimension](grids/dimension.png), [subspace overlap](grids/overlap.png)
(`python -m bsg.grid all docs/5-factor`).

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
~50-300 at eps 0.02; what that does and does not show: [below](#is-the-early-unigram-stage-token-frequency-guessing)), it learns all five factors within ~1-5k (eps 0.5) and ~0.3-1.5k (eps 0.02)
steps. n95 at the final layer first collapses to 3-5 (only some factors represented), then settles
at ~10 = 5 factors x 2 dimensions. The pairwise subspace overlaps of the factors spike while the
subspaces form and then go to ~0 (orthogonal), and the `factors` probe reaches R² ≥ 0.99. This is
the paper's early-factoring result, here under Eq. 33 noise.

### 2. Then the model moves towards Bayes, faster at larger eps

[scripts/paper5_toward_bayes.py](../../scripts/paper5_toward_bayes.py) estimates how far the model
has moved from the factored predictor towards Bayes. Writing the model as m = f + δ and Bayes as
b = f + Δ (all in log-probabilities: δ = log m − log f, Δ = log b − log f), and treating each KL
as half a squared distance in the Fisher metric at f, ‖u‖² = Σ_x f(x) u(x)² averaged over contexts,
so that KL(f‖m) ≈ ½‖δ‖², KL(b‖m) ≈ ½‖δ − Δ‖² and gap = KL(b‖f) ≈ ½‖Δ‖²,

    fraction = (gap − (KL(b‖m) − KL(f‖m))) / (2 gap),    other = KL(b‖m) − (1 − fraction)² gap

where `fraction` = ⟨δ, Δ⟩ / ‖Δ‖² is the projection of δ on Δ (0 = factored, 1 = full entangled
correction) and `other` ≈ ½‖δ − fraction · Δ‖² is the remaining error orthogonal to it.

The fraction is in fact exact: from the definitions of the three KLs,

    fraction = Σ_x (b − f)(x) · (log m − log f)(x) / (2 KL(b‖f))    (averaged over contexts),

how far the model's log-probabilities move away from `factored` in the direction in which Bayes
does. The numerator pairs the step f → b in probabilities with the step f → m in
log-probabilities, which needs no metric; since b − f ≈ f · Δ to first order, it is ⟨δ, Δ⟩ for
small steps. At m = b it gives (KL(b‖f) + KL(f‖b)) / (2 KL(b‖f)), which is 1 up to a third-order
correction. Only reading it as a projection between 0 and 1, and `other` as a non-negative orthogonal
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

Exact factored gaps (nats/token; Mess3 with the paper's parameters, ctx 8 including BOS, 4096 sequences):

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
  fixed level from one that grows with the gap; the gap and beta sweeps below show it grows nearly in proportion to the gap
  (halfway at a few times the gap, with a multiple that depends on eps and on the factors).
- 2B is the first run whose loss beats the factored predictor (excess 0.9x the gap, both seeds);
  1M+2B reaches the gap at 100k. Neither shows a loss plateau at `factored`: as in the 3M+2B run,
  the move towards Bayes starts while the orthogonal error is still several times the gap.
- n95 rises towards the end in all three runs, to 19 in 2B, whose joint belief has only 8
  dimensions. The 2B eps = 0 control below shows no such rise (13 → 14), so the late growth comes
  with learning the entangled correction; the KL-based fraction remains the measure to use.
- Together with stage 1: the number of factors sets both the length of the early plateau and the
  speed of the later move towards Bayes. The Bloch Walks set the size of the gap (the Mess3
  factors with the paper's parameters are nearly unpredictable) and are learned first.

## Is the early `unigram` stage token-frequency guessing?

A minimum of KL(unigram ‖ model) suggests a stage in which the model guesses tokens by their
frequency. That is two claims: (a) it ignores the context, and (b) its fixed output is the token
frequencies. The saved KLs test (a). With u = unigram, b = Bayes, m = model, averaged over contexts,

    A = Σ_x (b − u)(log m − log u) = KL(b‖u) + KL(u‖m) − KL(b‖m)

holds exactly. A is 0 if no context dependence points towards Bayes and about 2U at Bayes
(U = KL(b‖u)). At the minimum (`python scripts/unigram_stage.py docs/5-factor/0.5 ...`, mean of two
seeds, eps 0.5 unless noted):

| run | step | KL(u‖m) | same at position 0 / mean | A / 2U |
|---|---|---|---|---|
| 3M+2B, eps 0.02 | 155 | 1.3e-3 | 0.97 | 0.001 |
| 3M+2B | 997 | 1.2e-3 | 0.99 | 0.011 |
| 5M | 858 | 8.5e-4 | 1.01 | 0.005 |
| 1M+2B | 119 | 7.8e-4 | 0.54 | 0.075 |
| 2B | 60 | 8.8e-4 | 0.30 | 0.15 |
| 3M | 130 | 7.5e-4 | 0.40 | 0.22 |

- With five factors there is a real context-free stage: no measurable use of the context, and the
  remaining error is the same at position 0, which has no context, as elsewhere.
- With two or three factors the minimum is not a stage. The model already uses the context while its
  initial error is still falling, and the minimum is where the two balance.
- A only sees context dependence that points towards Bayes. The weights of 3M+2B, eps 0.5 show any
  kind: it makes up 1.3% of KL(u‖m) at step ~700 ([figure](0.5/unigram_stage.png), from
  `python scripts/unigram_stage.py runs/paper5_noise/eps0.5`), so claim (a) holds in full there.
- (b) cannot be tested in these runs. `unigram` is always the process's true token frequencies, and
  the label in `curves.png` is correct. But in every process outside `paper5_unigram` all tokens are
  equally frequent, so there the unigram distribution and the uniform distribution are the same: a
  model that learned the frequencies and one whose logits merely shrank towards zero give the same
  output.

The sweep [configs/sweeps/paper5_unigram.yaml](../../configs/sweeps/paper5_unigram.yaml) tests (b):
replaced tokens are drawn from a Zipf distribution (exponent 0.5) instead of a uniform one, so token
frequencies differ by up to 7.8x (3M+2B) and KL(uniform ‖ unigram) is 0.050 nats, ~40x the KL at the
minimum above. Frequency guessing then means a slope of ~1 of the model's log-probabilities on log
frequency, while context dependence and context signal are ~0; a uniform output has slope 0.

Results, mean of two seeds ([unigram/](unigram); 3M+2B_lowlr has a quarter of the learning rate):

| run | step | slope | KL(unigram ‖ m) | KL(uniform ‖ m) | context dependence / KL(unigram ‖ m) | context signal |
|---|---|---|---|---|---|---|
| 3M+2B | 20 | 0.99 | 8.5e-3 | 5.8e-2 | 11% | 0.000 |
| 3M+2B | 204 | 1.00 | 1.4e-3 | 5.1e-2 | 4% | 0.001 |
| 3M+2B | **641 (minimum)** | 1.00 | 1.2e-3 | 5.1e-2 | 1.4% | 0.002 |
| 3M+2B | 2010 | 1.00 | 2.8e-3 | 5.3e-2 | 63% | 0.27 |
| 3M+2B_lowlr | **2556 (minimum)** | 1.00 | 4.8e-4 | 5.0e-2 | 9% | 0.007 |
| 2B | **58 (minimum)** | 1.01 | 9.6e-4 | 2.4e-2 | 79% | 0.14 |
| 2B | 1012 | 1.01 | 4.4e-3 | 2.8e-2 | 88% | 0.83 |

![3M+2B](unigram/3M+2B/unigram_stage.png)
![2B](unigram/2B/unigram_stage.png)

- **3M+2B has a pure frequency-guessing stage, from step ~20-50 to ~1000-1400.** The slope is 1
  throughout, the output is ~40x closer to the token frequencies than to uniform, and at the minimum
  the context accounts for 1.4% of what is left of KL(unigram ‖ model). The stage ends when the context
  signal starts to rise (above 0.02 at steps 1012 / 1426).
- **2B learns the frequencies too, but has no such stage.** At its minimum 79% of KL(unigram ‖ model)
  is context dependence and 14% of the useful context signal is already there, the same as with equal
  frequencies (step 60, 0.15).
- **The stage is not exact, partly because the model follows recent batches.** Its remaining error is the same
  for every context, but ~30x (step 100) to ~200x (step 1000) that of counting all tokens seen so far.
  Over tokens it correlates at 0.7 with the frequency fluctuations of the last ~10-20 batches (steps
  100-200), which explains about half of its variance, and it is uncorrelated between the two seeds,
  which see different batches. At a quarter of the learning rate it is 2.2x smaller (5.8e-4 instead of
  1.3e-3). The other half of the variance is not explained by token counts.
- The end of the stage does not simply scale with the learning rate: with a quarter of it, the context
  signal passes 0.02 at 2867 / 3605 steps, 2.5-2.8x later, not 4x.

```bash
python -m bsg.sweep configs/sweeps/paper5_unigram.yaml --keep-going   # exports to docs/5-factor/unigram
python scripts/unigram_stage.py runs/paper5_unigram
```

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
  while the gap spans 46x; relative to the gap it stays at ~3x at eps 0.2 and 5.4x for 2B at eps 0.5 (b1.5 crosses at ~110 steps, before
  the fraction is in the small-KL regime; by 500 steps it is at 0.64 with the error at 2.8x the gap).
  A fixed 2.5e-4 would have kept b2 and b1.5 at `factored` until their orthogonal error was far
  below their gap; instead they passed halfway at 10x and 75x that level. So the model starts
  learning the entangled correction once it is a sizable share of what is left to fit. None of the
  large-gap runs fits below its gap first: there is no loss plateau at `factored`.
- With these runs alone the scaling looked less than proportional: within eps 0.5 the ratio fell
  from 5.4x (2B) to 4.4x (1M+2B) and 2x (3M+2B), whose halfway errors are all ~2.5-3e-4. The beta sweep below, at a single noise level and without Mess3 factors, shows that at
  fixed eps and factors the ratio barely depends on the gap: the fall from 2B to 3M+2B is a
  dependence on the factor set.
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

- Relative to the gap, the curves come much closer together. On the left the ten runs pass
  halfway over a ~75x range of orthogonal error; on the right they all pass halfway at a few times
  their gap, but the multiple depends on the setting:

  | setting | runs | orthogonal error / gap at halfway |
  |---|---|---|
  | 2B, eps 0.5 | beta 3, 2.5, 2, 1.5, 1.25 | 5.4, 5.9, 5.2, 3.6, 3.7 |
  | 2B, eps 0.2 | beta 3, 2 (beta 1.5 not reliable) | 2.9, 3.1 |
  | 1M+2B, eps 0.5 | - | 4.4 |
  | 3M+2B, eps 0.5 | - | ~2 |

  At comparable gaps the multiple is about half as large at eps 0.2 as at eps 0.5 (b3 eps 0.2, gap
  2.2e-4: 2.9x; b2.5 and b2 at eps 0.5, gaps 1.2e-4 and 3.4e-4: 5.9x and 5.2x). Within 2B at eps 0.5
  it drifts down from ~5.5x for the small gaps to ~3.7x for the largest ones; those cross within the
  first ~100-300 steps, where checkpoints are sparse and the fraction rises fast, so part of that
  drift may be resolution. A log-log fit of halfway error against gap over the seven 2B runs gives
  a slope of 0.86 (1 = proportional, 0 = fixed level); the eps 0.2 runs also have the larger gaps, so
  part of that slope may be the eps dependence rather than the gap.
- So the eps 0.5 coincidence (2B, 1M+2B and 3M+2B all at ~2.5-3e-4) was a narrow gap range, as
  suspected, not a fixed level. The factor set matters as much as eps: at eps 0.5 and the same gap
  as b2.5 (1.2e-4), 3M+2B passes halfway at ~2x instead of 5.9x, with 1M+2B (4.4x) in between. The
  3M+2B gap is 2.6x that of 2B, though the extra Mess3 factors are almost unpredictable on their
  own; measured against the 2B gap (4.6e-5) its halfway point would be at ~5.7x, like 2B. A likely
  reading is that the part of the gap the Mess3 factors add is learned later than the Bloch part;
  the log-linear probes below support this (pairs involving Mess3 are learned last).
- Again the orthogonal error curves barely depend on beta (right panel of the first figure): the
  gap sets when the model escapes, not how fast it fits the rest.
- n95 stays at 12-17 through 20k in every run, and the joint belief R² is ≥ 0.98, as in the eps 0.2
  runs.

Together with the gap sweep: the model starts learning the entangled correction once the rest of
its error is a few times that correction's size, across a ~50x range of gaps and two noise levels.
The multiple depends on eps (~3x at 0.2, 4-6x at 0.5 for 2B) and on the factors (smaller with more
factors), and only weakly on the gap within one setting. No run sits on a loss plateau at
`factored`.

## Log-linear view: first-order terms, then pairwise interactions

Prompted by an external note on this setup that compresses the joint belief in log space. Instead of
the 243-dim joint belief we use the positive table

    G(s1, s2, s3, y4, y5 | h) = P(Mess3 states S1..S3, next Bloch sub-tokens Y4, Y5 | h)   (3·3·3·4·4 = 432 cells)

Replacing each Bloch Walk's 3-dim predictive vector by its 4 next-sub-token probabilities loses
nothing (the 3x4 emission map has rank 3), and every cell is positive, so log G exists. log G is split
into ANOVA terms with sum-to-zero (orthonormal Helmert) bases, i.e. a hierarchical log-linear model:
order 0 (the normaliser, irrelevant after exp-and-normalise), order 1 (2+2+2+3+3 = 12 coordinates,
one function per factor), order 2 (57: three Mess3-Mess3 pairs x 4, six Mess3-Bloch x 6, one
Bloch-Bloch x 9), then 134, 156 and 72 for orders 3-5 (sum 432). Truncating at order k is the
least-squares best order-k log table (`ls1`, `ls12`). The KL-best ones within the same families are
the product of the marginals (order 1, `pm1`) and the max-entropy table with the true pairwise
marginals (order <= 2, `me12`, by iterative proportional fitting). A table is turned into a
prediction through the Mess3 emissions and the noisy channel, exactly as the Bayes prediction is;
KLs below are next-token KL(bayes || ·) in nats per joint token.

Scripts: [scripts/paper5_loglinear.py](../../scripts/paper5_loglinear.py) (the belief only, numpy),
[scripts/paper5_loglinear_probes.py](../../scripts/paper5_loglinear_probes.py) (probes of the weight
checkpoints, GPU; results in each run folder: `loglinear_probes.csv`, `loglinear_refs.json`,
`loglinear_probes.png`), [scripts/paper5_loglinear_checks.py](../../scripts/paper5_loglinear_checks.py)
(sections 4 and 5).

### 1. The entangled part of the belief is almost entirely pairwise

![log-linear orders of the belief](loglinear.png)

Top: next-token KL of PCA reconstructions with n components, of the table (blue) and of log G
(orange), with the exact references. Bottom: share of each log-PC in each ANOVA order. Vertical
lines: 13 and 70 components, where orders 0 + 1 and 0 + 1 + 2 end if the log-PCs are sorted by order. 24,000
contexts per eps (positions after 1-8 tokens). Exact references, eps 0.5 and 0.02 on the runs'
evaluation sets (`loglinear_refs.json`), eps 0.1 from `paper5_loglinear.py`:

| | eps 0.5 | eps 0.1 | eps 0.02 |
|---|---|---|---|
| order 2 share of the log variance (orders 1-5) | 6.5% | 0.7% | 0.06% |
| orders 3-5 share | 0.03% | 0.04% | 0.007% |
| `ls1`, least-squares order 1 | 3.6e-4 | 1.2e-3 | 1.7e-4 |
| `pm1`, product of marginals | 9.1e-5 | 1.5e-4 | 2.1e-5 |
| `ls12`, least-squares order <= 2 | 8.5e-7 | 7.0e-5 | 1.7e-5 |
| `me12`, max-ent pairwise | 1.0e-7 | 1.1e-6 | 1.6e-7 |
| gap closed by pairwise terms, `1 - me12/pm1` | 99.9% | 99.2% | 99.2% |
| factored gap (factored filter, for comparison) | 1.2e-4 | - | 5.6e-5 |

- The kinks of the log-PCA curve sit at 13 and 70 = 1 + 12 and 1 + 12 + 57: the first ~13 log-PCs
  span order 0 + 1 (overlap 1.000 at eps 0.1), the next ~57 order 2, then order 3 (bottom row). The
  extra component is the normaliser. At eps 0.5 two order-1 directions have little variance and sit
  at PCs 52-53, which is the sharp drop near 55 in both curves.
- Least squares in log space weights all 432 cells equally. Within the same family the KL-best
  table is 4-8x better at order 1 and 8-110x better at order <= 2, so `ls1`/`ls12` are weak
  references for "the best first-order / pairwise predictor". `pm1` is below the factored gap (1.3x at
  eps 0.5, 2.7x at eps 0.02): the factored filter also loses through its error feeding back into
  later updates.
- Beyond the exact marginals, the entangled correction is, to within 1%, the pairwise terms. The
  step from `factored` to Bayes also corrects the marginals themselves (the factored filter's are
  slightly off): 11-63% of the gap, see section 6.

**Two Bloch Walks, at the parameters of the trained runs.** The same analysis for the 2B runs of the
gap sweep (eps 0.2) and the beta sweep (eps 0.5, with escape/2B as beta 3). The table P(Y1, Y2 | h) has
16 cells: order 0, 1 and 2 have 1, 6 and 9 dims. Parameters come from each run's `config.yaml`;
65,536 contexts sampled like the run's evaluation set (after 0-7 tokens). Vertical lines: 7 and 16
components, the ends of orders 0 + 1 and 0 + 1 + 2 (16 is the right border of the bar panels).

![log-linear orders, 2 Bloch Walks, eps 0.2](gap/loglinear.png)

![log-linear orders, 2 Bloch Walks, eps 0.5](beta_eps0.5/loglinear.png)

- With two factors the pairwise terms are the whole table, so the order <= 2 references have KL 0 and
  are not drawn. `ls1` and `pm1` agree with the runs' `loglinear_refs.json` to within 1.2%.
- Probability PCA is exact from 8 components: the table is linear in the 9-dim joint belief, which
  sums to 1. Log-probability PCA needs all 16.
- At eps 0.2 the log-PCs are sorted by order for every beta: 7 of order 0 + 1, then 9 of order 2, and
  the reconstruction with 7 components reaches `ls1`. At eps 0.5, also for every beta, two order-1
  directions have so little variance that they come after four order-2 directions (PCs 10-11), and the
  log-PCA curve drops there. This is the 3M+2B effect at PCs 52-53 above; it depends on eps, not beta.
- Smaller beta makes the pairwise part larger: the KL of `pm1` grows from 1.0e-4 (beta 3) to 1.5e-3
  (beta 1.5) at eps 0.2, and from 3.5e-5 (beta 3) to 1.2e-3 (beta 1.25) at eps 0.5.

**Three to five Bloch Walks** (beta 3, eps 0.5; 64, 256 and 1,024 cells, 24,000 contexts after 0-7 tokens,
the first 120 components for 4 and 5 factors):

![log-linear orders, 3 to 5 Bloch Walks, eps 0.5](bloch_count/loglinear.png)

| | 2B | 3B | 4B | 5B |
|---|---|---|---|---|
| leading log-PCs of pure order 1 (2 per factor) | 4 | 6 | 8 | 10 |
| first log-PC of mainly order 3 | - | 35 | 62 | 97 |
| `pm1`, product of marginals | 3.5e-5 | 1.2e-4 | 2.5e-4 | 4.1e-4 |
| `pm1` per factor pair | 3.5e-5 | 4.0e-5 | 4.1e-5 | 4.1e-5 |
| `me12`, max-ent pairwise | 0 | 2.9e-7 | 1.2e-6 | 3.1e-6 |

- Two order-1 directions per factor lead. The third of each factor has so little variance that it is
  mixed with order 2, as for 2B at eps 0.5 (there PCs 10-11).
- About 90% of the order-2 directions come before the first order-3 one (24 of 27, 48 of 54, 80 of 90); a few
  follow later (3B: PCs 43-44, 4B: 94-99).
- The loss of `pm1` is proportional to the number of factor pairs, and pairwise terms remove at least
  99.2% of it.

### 2. In the model: first-order terms, then pairwise terms, one pair type after another

Affine probes from the residual stream to each order's coordinates, held-out R² pooled over the
coordinates (basis-independent), mean of 2 seeds, final layer before the last LayerNorm. 3M+2B,
eps 0.5 ([0.5/loglinear_probes.png](0.5/loglinear_probes.png)):

| step | 1.5k | 3.2k | 6.3k | 13k | 28k | 59k | 118k | 250k |
|---|---|---|---|---|---|---|---|---|
| order 1 | 0.16 | 0.38 | 0.92 | 0.96 | 0.97 | 0.98 | 0.99 | 0.99 |
| order 2 | 0.12 | 0.17 | 0.32 | 0.37 | 0.51 | 0.60 | 0.72 | 0.83 |
| Bloch-Bloch | 0.18 | 0.58 | 0.61 | 0.77 | 0.86 | 0.90 | 0.92 | 0.94 |
| Mess3-Bloch | 0.11 | 0.20 | 0.44 | 0.58 | 0.80 | 0.88 | 0.91 | 0.92 |
| Mess3-Mess3 | 0.12 | 0.13 | 0.26 | 0.25 | 0.35 | 0.44 | 0.62 | 0.77 |

- Order 1 is learned between ~1.5k and 6k steps (Bloch factors by ~3k, Mess3 by ~6k: the early
  factoring of section 1 above). Orders 3-5 stay at R² ≈ 0.
- *Where order 1 starts depends on the vocabulary, not the factors.* At step 0 the order-1 probe
  reads 0.05 / 0.10 in 3M+2B / 5M, but 0.33-0.65 in the runs with 16-48 tokens. The cause is the
  last token: alone, it predicts 0.66-0.88 of the order-1 coordinates in every run (3M+2B 0.70,
  5M 0.66, 3M 0.70, 1M+2B 0.76, 2B runs 0.68-0.88; 0.49 at eps 0). The position adds nothing, and
  the last two tokens give 0.86-0.92. The untrained embedding carries exactly that much when V ≤
  d_model = 120 (random vectors for 16-48 tokens are linearly independent), but only 0.17-0.18
  with 432 tokens and 0.30 with 243. The four untrained blocks lose a further part (final layer
  0.33-0.65 and 0.05-0.10), which reproduces step 0 of `loglinear_probes.csv` to within 0.01 in
  every run. So only with V > d_model is there a moment when order 1 is learned. It comes as the
  model leaves the unigram phase: R² passes 0.5 within about 2× of the exit and 0.9 within 1.3-6×
  of it (exit / 0.5 / 0.9: 3M+2B 2.5k / 3.7k / 6.2k, eps 0.02 260 / 650 / 1.7k, 5M 3.0k / 1.9k /
  3.9k). With fewer tokens, the untrained stream already holds the last token's share, and the
  probe finishes (0.9) 3-17× after the exit. [scripts/paper5_order1_tokens.py](../../scripts/paper5_order1_tokens.py),
  CPU, ~1.5 min: [order1_tokens.png](order1_tokens.png), [order1_tokens.csv](order1_tokens.csv).
  Over training ([order1_tokens_training.png](order1_tokens_training.png)), the order-1 probe of
  the three large-vocabulary runs creeps up during the unigram phase (final layer ≤ 0.13 / 0.16 in
  0.02 / 0.5 until the exit). It then rises steeply and passes the mean order-1 log-belief given
  the last token without stopping there: at ~880 (0.02, exit 260) and ~4.7k (0.5, exit 2.5k), and
  0.94 / 0.92 one checkpoint later. 5M rises earlier relative to its exit: from ~1k (0.27), passing
  the last-token level at ~2.6k, before its exit at 3.0k, and 0.95 at 4.3k. Checkpoints are about 3 per decade, so a short
  stay at that level would not show.
- *The dip of KL(last_token ‖ model) is the short-context stage of order 1.* In most runs this KL
  falls to a minimum and rises again: the model passes the `last_token` predictor on its way to Bayes.
  How deep the dip is, relative to where the curve ends, depends on how far Bayes is from
  `last_token`, not on the vocabulary. In absolute terms the model gets about equally close to
  `last_token` in every run with two Bloch Walks: a minimum of 0.4-1.8e-3 nats (gap, β, 2B, 1M+2B).
  eps 0.02 never gets close (2.5e-2). So the relative depth below is mostly set by KL(bayes ‖
  last_token). Minimum as a fraction of KL(bayes ‖ last_token), where every run ends: 0.07-0.10 in the gap runs at eps 0.2
  and 0.03 at eps 0 (Bayes far, 1-6e-2); 0.45 at eps 0.02 (5.5e-2); 0.46-0.60 in the β sweep; 0.80 /
  0.84 in 1M+2B / 2B (eps 0.5 washes out the longer memory, so `last_token` is close to Bayes). There is
  none in 3M+2B at eps 0.5, 5M or 3M (minimum at the end). 3M has 27 tokens, and 0.02 has 432, so the
  vocabulary does not decide whether there is a dip. It decides when the dip comes, which lines up
  with the order-1 probe (final layer; steps from `metrics.csv` and `loglinear_probes.csv`):

  | run | leaves unigram | order-1 R² reaches the last-token level | dip (minimum) | order-1 R² at the dip / from the last two tokens | order-1 R² > 0.9 |
  |---|---|---|---|---|---|
  | gap b1.5 / b2 / b3, eps 0.2 | 29 / 39 / 63 | 63 / 76 / 145 | 158 / 188 / 251 | 0.88 / 0.88, 0.83 / 0.81, 0.70 / 0.68 | 201 / 396 / 1.1k |
  | gap b3, eps 0 | — | 74 | 149 | 0.52 / 0.50 | 951 |
  | β 1.25 / 1.5 / 2 / 2.5 | 62-137 | 65 / 97 / 205 / 394 | 163 / 385 / 683 / 1.1k | 0.89-0.92 / 0.88-0.91 | 200 / 247 / 483 / 1.0k |
  | escape/2B, 1M+2B | 211, 282 | 601, 405 | 2.1k, 2.1k | 0.91 / 0.87, 0.91 / 0.91 | 1.6k, 1.7k |
  | 0.02 (3M+2B) | 260 | 876 | 651 | 0.50 / 0.86 | 1.7k |

  In every small-vocabulary run, the dip comes 1.5-5× after the order-1 probe has reached what the
  last token alone gives, at a point where the probe reads what the last two tokens give (within 0.04).
  The KL to `last_token` then rises again as the probe goes past that level towards 0.99, i.e. as
  the model starts to use older tokens. Since there the last token is in the stream from step 0,
  this all happens within a few hundred steps of the unigram exit (gap runs), or a few thousand
  (2B, 1M+2B). eps 0.02 is the exception: its dip comes before the stream holds even the last token's
  share (R² 0.50 against 0.71; it reaches it at 876). It coincides with the order-1 probe passing
  0.5 (647), the stage where the 432-token run first learns to carry the last token.
- *The loss stops at `last_token`'s loss only where the model gets close to `last_token` and
  `last_token` is far from Bayes.* Plateaus measured by
  slope: the local slope of log KL(bayes ‖ model) against log step (fit over ±0.1 decade), and a
  plateau where |slope| < 0.3 for at least 0.15 decade. Level: the plateau's median KL relative to
  KL(bayes ‖ last_token).

  | run | dip depth | plateau at about the `last_token` loss | slope where the loss crosses it |
  |---|---|---|---|
  | gap b3, eps 0 | 0.03 | steps 79-188, 0.38 decade, 1.0× | −0.09 |
  | gap b2 / b3 / b1.5, eps 0.2 | 0.07 / 0.08 / 0.10 | 100-211 / 126-335 / 94-188, 0.32 / 0.42 / 0.30 decade, 1.0-1.1× | −0.19 / −0.38 / −0.20 |
  | 0.02 | 0.45 | none (its only plateau is the unigram one, 16-232) | −1.72 |
  | β 1.25 / 1.5 / 2 / 2.5 | 0.46-0.60 | none at the level; b2.5 pauses at 1.7× (575-858) | −0.44 to −0.61 |
  | escape/1M+2B, 2B | 0.80, 0.84 | pauses at 1.8-2.1× (1.1-1.5k, 500-890) | −0.81, −0.65 |
  | 0.5, plateau/5M | none | none (only the unigram plateaus, 1.35-1.42 decades) | −0.85, −0.73 |
  | plateau/3M | none | none | −0.32 |

  In the gap runs the loss stops at exactly the `last_token` loss for 0.3-0.4 decade, at the steps of
  their dips (149-251): the model really sits at the last-token predictor. Everywhere else it passes
  that loss at a slope of −0.3 to −1.7, after at most a short pause at about twice it. eps 0.02, with
  a dip of 0.45, crosses it at its steepest. Within the gap runs the plateau length does not order by
  depth (too small a range). Measured instead as time spent within ×1.5 of that loss, there is no
  relation at all (0.2-1.1 decades, longest in 3M without a dip), since that also counts a slow
  passage. With |slope| < 0.15 only gap b3 at eps 0 keeps its plateau (0.20 decade); the split
  between the gap runs and the rest holds for both thresholds. The dip depth of 2B (0.84) is from the
  bullet above; the script counts a dip only if the curve rises by more than 15% after it, which 2B's
  does not. [scripts/paper5_last_token_plateau.py](../../scripts/paper5_last_token_plateau.py), seconds
  -> [last_token_plateaus.csv](last_token_plateaus.csv).

  Neither absolute measure of the dip alone predicts the plateau:

  | run | KL(bayes ‖ last_token) | minimum of KL(last_token ‖ model) | rise after it (end − minimum) | plateau |
  |---|---|---|---|---|
  | gap b3, eps 0 | 6.0e-2 | 1.6e-3 | 6.1e-2 | yes |
  | 0.02 | 5.5e-2 | 2.5e-2 | 3.3e-2 | no |
  | gap b2 / b1.5 / b3, eps 0.2 | 1.1-1.9e-2 | 0.9-1.7e-3 | 0.95-1.7e-2 | yes |
  | β 1.25-2.5 | 0.7-3e-3 | 0.4-1.8e-3 | 0.35-1.3e-3 | no |
  | unigram/2B, 1M+2B, 2B | 0.45-0.75e-3 | 0.4-0.6e-3 | 0.05-0.55e-3 | no |

  - The rise after the minimum follows KL(bayes ‖ last_token), since every curve ends there. It
    orders the runs as the relative depth does, except for 0.02: second-largest rise, but no plateau.
    It rises because Bayes is far from `last_token`, not because the model stopped at it.
  - The minimum alone does not separate them either: the β runs get as close to `last_token` in nats
    as the gap runs, without a plateau.
  - What the plateau needs is both: the model within about 1e-3 nats of `last_token`, and `last_token`
    more than about 1e-2 nats from Bayes. The relative depth combines the two. It is also what a
    plateau on a log-log plot shows: the loss sits visibly at KL(bayes ‖ last_token) only if the
    model's distance from `last_token` is a small fraction of it.

  In the gap runs the plateau is where order 1 stalls at the short-context level. Order-1 R² is from
  the final layer, with all layers together in brackets at the exit. Steps between probe checkpoints
  are interpolated in log step. Sources: `loglinear_probes.csv`, `kl_crossings.csv`,
  `order1_tokens.csv` and `last_token_plateaus.csv`. In the plateau column, a value in brackets is a
  pause at about twice the `last_token` loss instead.

  | run | vocab | R² at step 0 | leaves unigram: step, R² there | mean order-1 log-belief given the last token / last two tokens | R² reaches the last-token level at | plateau at the `last_token` loss: steps, R² start → end | R² reaches 0.95 at |
  |---|---|---|---|---|---|---|---|
  | gap b1.5, eps 0.2 | 16 | 0.62 | 29: 0.80 (0.89) | 0.86 / 0.88 | 63 | 94-188: 0.88 → 0.90 | 444 |
  | gap b2, eps 0.2 | 16 | 0.56 | 39: 0.74 (0.83) | 0.80 / 0.81 | 76 | 100-211: 0.81 → 0.84 | 643 |
  | gap b3, eps 0.2 | 16 | 0.46 | 63: 0.62 (0.70) | 0.68 / 0.68 | 145 | 126-335: 0.67 → 0.72 | 2.4k |
  | gap b3, eps 0 | 16 | 0.33 | — | 0.49 / 0.50 | 74 | 79-188: 0.50 → 0.57 | 1.8k |
  | β 1.25 | 16 | 0.65 | 62: 0.82 (0.91) | 0.83 / 0.91 | 65 | — | 582 |
  | β 1.5 | 16 | 0.64 | 69: 0.82 (0.91) | 0.86 / 0.91 | 97 | — | 760 |
  | β 2 | 16 | 0.62 | 97: 0.82 (0.90) | 0.88 / 0.90 | 205 | — | 1.5k |
  | β 2.5 | 16 | 0.60 | 137: 0.81 (0.89) | 0.87 / 0.88 | 394 | (1.7×, 575-858: 0.88 → 0.89) | 2.6k |
  | escape/2B | 16 | 0.58 | 211: 0.82 (0.88) | 0.86 / 0.87 | 601 | (2.1×, 501-891: 0.86 → 0.87) | 4.0k |
  | escape/1M+2B | 48 | 0.34 | 282: 0.70 (0.89) | 0.76 / 0.91 | 405 | (1.8×, 1.1-1.5k: 0.88 → 0.89) | 6.2k |
  | plateau/3M | 27 | 0.58 | — | 0.70 / 0.92 | 45 | — | 831 |
  | plateau/5M | 243 | 0.10 | 3.0k: 0.75 (0.85) | 0.66 / 0.91 | 2.6k | — | 4.2k |
  | 0.02 | 432 | 0.05 | 260: 0.16 (0.34) | 0.71 / 0.86 | 876 | — | 3.0k |
  | 0.5 | 432 | 0.05 | 2.5k: 0.31 (0.51) | 0.70 / 0.91 | 4.7k | — | 10.9k |

  - At the unigram exit order 1 is still rising, between its value at initialisation and the
    last-token level. This holds in every run with an exit except plateau/5M, which passes the
    last-token level (2.6k) just before its exit (3.0k). The others reach that level 1.05-3.4× after
    their exit.
  - Gap runs: the plateau starts as order 1 reaches the last-token level (1-1.5× later; b3 at 126,
    just before the level at 145). At its start the probe reads within 0.02 of the two-token level.
  - Gap runs: during the plateau order 1 barely moves, +0.02 to +0.07 over it. Between the
    checkpoints at 75 and 158 it gains 0.01-0.04, against 0.04-0.07 between 37 and 75 and 0.05-0.20
    between 158 and 316.
  - Gap runs: after the plateau it picks up again and reaches 0.95 at 444-2.4k. This is the part that
    needs older tokens, and the loss leaves `last_token` with it.
  - In its pause (1.1-1.5k) order 1 in escape/1M+2B reads 0.88-0.89, near the two-token level
    (0.91), but the predictions are far from what two tokens allow. The plateau height of the
    two-token predictor P(x_{t+1} | x_{t-1}, x_t) is KL(bayes ‖ two_token) = 1.25e-4
    ([escape/1M+2B/two_token.json](escape/1M+2B/two_token.json); not drawn in the loss panels). It
    is 6× below the `last_token` loss (7.4e-4) and just above `factored` (7.2e-5). In the pause the
    loss is 10-11× it. The loss passes it only at 42k, at slope −1.2 with no pause, when order 1 is
    at 0.99. So whatever the stream holds about the last two tokens in the pause, the output does
    not yet predict as well as two tokens allow. The order-1 R² measures a linear read of the log
    belief. It does not measure how well the next-token distribution matches.
    [scripts/add_two_token_ref.py](../../scripts/add_two_token_ref.py) computes it from the rebuilt
    eval set (on CPU: a different sample, on which `last_token` comes out at 7.3e-4 instead of
    7.4e-4).
  - The runs with neither a plateau nor a pause in the table pass the last-token level without
    slowing down: β 1.25-2 within 1.05-2.1× of their exit. In plateau/3M, 0.5, 0.02 and plateau/5M the two-token level is far above the
    last-token one (0.86-0.92 against 0.66-0.71), so a stage that holds only the last token does not
    stop order 1 there. They do not stop at the two-token level either. 5M, 0.02 and 0.5 cross it
    within one probe interval (0.51 → 0.95 between 2.0k and 4.3k, 0.74 → 0.94 between 918 and 1.9k,
    0.38 → 0.92 between 3.2k and 6.3k), while the loss falls at its steepest (slope −1 to −2). 3M
    crosses it between 432 and 962 at slope −0.7 to −0.9. Its only slow stretch comes earlier, just
    after the last-token level: slope −0.3 to −0.4 around 100-200, at R² 0.72-0.79 and about 5× the
    `last_token` loss, too short (< 0.15 decade) to count as a plateau. A stall shorter than a factor
    2 in steps would fall between probe checkpoints, but the loss curves show none.

  So in the gap runs one stage shows up three times: the loss plateau at the `last_token` loss, the dip
  of KL(last_token ‖ model) and the stall of the order-1 probe. In it the model holds the belief of the
  last one or two tokens and nothing older. The probe checkpoints are a factor of 2 apart (37, 75, 158,
  316, 667): each plateau contains only the one at 158, so the stall rests on two or three points
  per run, while the loss curves have about 40 points per decade.
- Order 2 follows slowly and passes 0.5 at ~28k, a little before the fraction towards Bayes passes
  halfway (~45k).
- By pair type: Bloch-Bloch first, then Mess3-Bloch, Mess3-Mess3 last. This is the ordering
  suspected in the beta sweep ("the part of the gap the Mess3 factors add is learned later").
- eps 0.02 ([0.02/loglinear_probes.png](0.02/loglinear_probes.png)): the pooled order-2 R² stays at
  ~0.1, because order 2 is only 0.06% of the log variance. By pair type, Bloch-Bloch rises from 0.11
  (2k) to 0.49 (40k), 0.71 (190k) and 0.81 (400k); the Mess3 pairs peak at ~0.13 around 1-2k and
  fall to 0. At this noise level the Mess3 share of the gap is negligible (3M alone: 1.5e-7), so the
  model learns the part of the correction that matters.
- 1M+2B and 5M show the same two stages (order 1 at 0.95 by ~4k in 5M, order 2 at 0.58 by 20k). In
  the two-factor runs, R² is already 0.4-0.6 at initialisation for most runs (b3 eps 0.2: 0.17): the
  last token, carried by the embeddings, explains much of a Bloch Walk belief. Their curves are less
  clean as a result.

### 3. Readouts from the probes vs the model

The probed order-1 and order-2 coordinates, exponentiated, normalised and pushed through the exact
emissions and channel, give a predictor whose KL can be compared with the model's. Two swaps replace
one probed order by the true one. Final checkpoint, mean of 2 seeds:

| run | gap | model | readout `ls12` pre-LN | post-LN | all layers | probed 1 + true 2 | true 1 + probed 2 |
|---|---|---|---|---|---|---|---|
| 3M+2B eps 0.5 (250k) | 1.2e-4 | 1.4e-4 | 8.2e-5 | 9.2e-5 | 5.6e-5 | 4.8e-5 | 2.3e-5 |
| 3M+2B eps 0.02 (400k) | 5.6e-5 | 3.7e-4 | 6.6e-4 | 3.4e-4 | 3.6e-4 | 6.5e-4 | 1.1e-4 |
| 1M+2B (100k) | 7.2e-5 | 8.0e-5 | 3.8e-5 | 3.7e-5 | 2.7e-5 | 2.7e-5 | 5.6e-6 |
| 5M (20k) | 1.8e-5 | 2.3e-4 | 6.0e-5 | 6.1e-5 | 4.0e-5 | 4.4e-5 | 3.1e-5 |
| 2B eps 0.5 (100k) | 4.6e-5 | 4.2e-5 | 2.0e-5 | 1.8e-5 | 1.6e-5 | 1.7e-5 | 1.6e-6 |
| 2B b3 eps 0.2 (50k) | 2.2e-4 | 3.7e-4 | 3.0e-4 | 2.5e-4 | 2.3e-4 | 2.6e-4 | 1.8e-5 |
| 2B b1.5 eps 0.2 (50k) | 2.1e-3 | 4.4e-4 | 4.4e-4 | 4.0e-4 | 2.0e-4 | 3.0e-4 | 1.0e-4 |
| 2B b2 eps 0.5 (20k) | 3.4e-4 | 2.4e-4 | 8.8e-5 | 8.0e-5 | 6.0e-5 | 6.9e-5 | 1.0e-5 |

- In most runs the readout is better than the model: at eps 0.5 the residual stream linearly holds
  enough first- and second-order information to beat the factored gap (8.2e-5 < 1.2e-4) while the
  model's own output does not (1.4e-4). This does not mean the model wastes information: the
  readout is trained on the true coordinates and is handed the exact nonlinear map from log table to
  next-token probabilities (a log-sum through the Mess3 emissions), whereas the model's logits are a
  linear function of the normalised final residual.
- eps 0.02 is the exception, and there the final LayerNorm matters: read before it, the readout is
  worse than the model (6.6e-4 vs 3.7e-4); read after it, it matches (3.4e-4).
- The remaining readout error comes mostly from the first-order probe: probed 1 + true 2 is 1.4-15x
  worse than true 1 + probed 2 in every run, although order-1 R² is 0.977-0.997. Order 1 carries
  ~91-99.9% of the log variance, so a 1% miss there costs more than the missing pairwise structure.
- Early in training the readout curves sit at the unigram level (step 0: 5.9e-3 vs
  KL(bayes ‖ unigram) = 6.1e-3 at eps 0.5; 0.12 vs 0.127 at eps 0.02), not at the model's: a
  supervised probe can always predict the average table. Here the unigram predictor is exactly
  uniform over the 432 tokens (Mess3 and Bloch Walk sub-tokens are stationary-uniform), which is
  also the order-0-only table.

### 4. Pairwise R² measures size, not importance for the loss

In 1M+2B the Mess3-Bloch R² is above the Bloch-Bloch R² until ~10k (0.72 vs 0.60 at 1k), then they
meet (0.94 / 0.95 at 100k). Pooling the two Mess3-Bloch pairs does not cause this (R² is a ratio, a
variance-weighted average over the pairs). `paper5_loglinear_checks.py pairs`:

| term (1M+2B, eps 0.5, 65k contexts) | coordinates | share of log variance | per coordinate |
|---|---|---|---|
| Mess3 (order 1) | 2 | 0.709 | 0.355 |
| each Bloch Walk (order 1) | 3 | 0.125 | 0.042 |
| each Mess3-Bloch pair | 6 | 0.0100 | 0.0017 |
| Bloch-Bloch pair | 9 | 0.0031 | 0.0003 |

| max-ent model: all single marginals plus | next-token KL | share of the gap beyond the product of marginals closed |
|---|---|---|
| no pairs (= product of marginals) | 5.4e-5 | 0 |
| the two Mess3-Bloch pairs | 3.5e-5 | 35% |
| the Bloch-Bloch pair | 1.4e-5 | 74% |
| all pairs | 2.5e-8 | ~100% |

The Mess3-Bloch terms are ~5x larger per coordinate in log space, mostly because the Mess3 belief
itself varies most in log space, but they matter less for prediction: the Bloch-Bloch pair alone
closes ~3/4 of the gap left by the product of marginals. Mess3 emissions are nearly uniform, so large movements of its
log-belief barely change the tokens. Half of the R² difference is present at initialisation (0.28
vs 0.22). With 48 tokens ≤ d_model the untrained embedding holds the last token completely, so
whatever the last token says about a term is in the stream from the start. Which pair type gets more
is set by how much the last token says about it, not by the term's size in log space: alone, it
explains 0.85 of the Mess3-Bloch coordinates and 0.65 of the Bloch-Bloch ones
([order2_tokens.png](order2_tokens.png), below). So R² comparisons between terms of very different size do not say which one the model
learns first in a loss-relevant sense; log coordinates with equal weight per cell inflate factors
whose beliefs move a lot without changing predictions.

**In 3M+2B the size order is the reverse of the learning order, and the loss order matches it.**
`paper5_loglinear_checks.py sizes` gives the log size of each pair type (65k contexts per run; the
1M+2B row reproduces the table above). The share of the gap is the `fisher_split` size of section 6
(½‖βΔ‖²), divided by the number of pairs for "per pair". R² is pooled over the pairs of a type
(a variance-weighted average), so it is a per-pair quantity.

| run | pair type | pairs | log size per coordinate | share of the gap | per pair |
|---|---|---|---|---|---|
| 3M+2B eps 0.5 | Bloch-Bloch | 1 | 1.2e-4 | 23% | 23% |
| | Mess3-Bloch | 6 | 5.9e-4 | 37% | 6% |
| | Mess3-Mess3 | 3 | 3.4e-3 | 4% | 1.3% |
| 1M+2B eps 0.5 | Bloch-Bloch | 1 | 3.4e-4 | 48% | 48% |
| | Mess3-Bloch | 2 | 1.7e-3 | 20% | 10% |
| 3M+2B eps 0.02 | Bloch-Bloch | 1 | 9.2e-6 | 31% | 31% |
| | Mess3-Bloch | 6 | 8.2e-6 | 4% | 0.7% |
| | Mess3-Mess3 | 3 | 1.4e-5 | 0.2% | 0.07% |

- In every mixed run the Bloch-Bloch pair carries the most of the gap per pair. At eps 0.5 it is
  also the smallest term in log space. Summed over the pairs, Mess3-Bloch is the larger part of the
  gap in 3M+2B at eps 0.5 (37% against 23%).
- In 3M+2B at eps 0.5, until ~700 steps, before anything is learned, the pair-type R² drift up in
  order of size: Mess3-Mess3 0.20, Mess3-Bloch 0.18, Bloch-Bloch 0.14 at 706. At the loss drop
  Bloch-Bloch jumps to 0.58 (3.2k) while the other two fall back to 0.11-0.20. Mess3-Bloch follows
  (0.44 at 6.3k, 0.80 at 28k), Mess3-Mess3 last (0.77 at 250k). The learned order is the order of
  the gap per pair and the reverse of the size order.
- In 1M+2B the untrained model starts Mess3-Bloch ahead (0.28 vs 0.22) because the last token says
  more about it (0.85 vs 0.65; the 48-token embedding carries both fully, the untrained blocks keep
  about a third). Both gain about the same over the first 1k steps (+0.44, +0.38), then Bloch-Bloch
  catches up and they meet at ~20k. Read from the output and weighted by the loss (section 6),
  Bloch-Bloch leads from ~5k: the model learns it first there too, and the probe mixes that with size.
- At eps 0.02 only Bloch-Bloch rises (section 2); the Mess3 pairs carry under 1% of the gap per pair.
- *The last token already fixes much of order 2*
  ([order2_tokens.png](order2_tokens.png), from [order1_tokens.csv](order1_tokens.csv)): the same
  check as order1_tokens.png (section 2) for the order-2 coordinates, pooled and per pair type.
  The mean order-2 log-belief given the last token reaches R² 0.60-0.91 pooled in most runs
  (3M 0.91, 5M 0.89, 3M+2B eps 0.5 0.88, 1M+2B 0.82, 2B 0.60-0.89), about as much as for order 1
  (0.66-0.88). Exceptions: gap b3 eps 0.2 (0.26), 3M+2B eps 0.02 (0.42) and eps 0 (0.03, where order 2
  has no variance: log G is exactly first order). The last two tokens add up to 0.10 pooled (Mess3-Mess3
  reaches 0.99 in 3M, 5M and 3M+2B eps 0.5). As for order 1, the untrained embedding holds all of it when
  V ≤ 120, but only 0.11-0.23 pooled with 432 tokens and 0.42 with 243 (5M), and the untrained blocks pass on about a
  third to two thirds (final layer 0.18-0.59 pooled with ≤ 48 tokens, ≤ 0.09 with 243-432). By pair
  type in 3M+2B eps 0.5 the last token explains Mess3-Mess3 most (0.90), then Mess3-Bloch (0.84),
  Bloch-Bloch least (0.65), the size order again; the trained model ends in the reverse order. At
  eps 0.02 it explains Bloch-Bloch hardly at all (0.05), but the trained model reads it at 0.81: that
  part needs older tokens. Mess3-Bloch and Mess3-Mess3 end near 0 there (0.83 for Mess3-Mess3 from
  the last token alone), the pair types that carry under 1% of the gap.
- Three runs agree with "the pair that matters most per pair is learned first", and size predicts
  the wrong order in 3M+2B. This is a correlation, not a test of cause.

### 5. eps 0 control: the final layer holds the factors and no linear product features

Without noise the joint belief is exactly the product of the factor beliefs, and log G is exactly
first order (`ls1` KL ≈ 4e-17 in [gap/b3_eps0](gap/b3_eps0)). Factored and joint representations
then carry the same information, but the joint one is not linear in the factored one. The `belief`
and `factors` probes of the 2B runs (metrics.csv; mean of 2 seeds; L4 = final residual):

| step | 300 | 1k | 3k | 10k | 30k | 50k |
|---|---|---|---|---|---|---|
| eps 0: joint R², L4 / all layers | 0.54 / 0.61 | 0.69 / 0.85 | 0.73 / 0.92 | 0.66 / 0.89 | 0.61 / 0.86 | 0.59 / 0.85 |
| eps 0: factor R², L4 | 0.71 | 0.92 | 0.97 | 0.99 | 0.99 | 0.99 |
| eps 0: n95, L4 | 28.5 | 26.5 | 18.5 | 14 | 13 | 14 |
| eps 0.2 (b3): joint R², L4 | 0.60 | 0.79 | 0.91 | 0.96 | 0.98 | 0.98 |

What a perfect factored representation gets for the joint belief, from exact beliefs
(`paper5_loglinear_checks.py ceiling`):

| features (exact beliefs, 8192 sequences, positions 0-7) | eps 0 | eps 0.2 |
|---|---|---|
| the two factor beliefs, linear | 0.56 | 0.63 |
| + their pairwise products | 1.000 | 0.993 |
| product of the marginals vs joint (no fit) | 1.000 | 0.980 |

- At eps 0 the final layer ends exactly at the factored ceiling (0.59 vs 0.56) with factor R² 0.99:
  linearly it holds the factor beliefs and no product features. (Not nothing else: ~27% of its
  variance lies outside the 4 directions of the factor beliefs, see
  [pca_geometry.md](pca_geometry.md).) The next-token log probability is a sum over the factors, so
  the products are never needed.
- On the way there, the final layer briefly carries product features (joint R² peaks at 0.73 around
  3k) and then compresses them away while n95 falls from ~26 to 13-14. Earlier layers keep more
  (all layers: 0.85).
- With noise (b3 eps 0.2) the joint R² rises to 0.98, far above its factored ceiling of 0.63: there
  the products are needed and are represented.

### 6. On the model's output, weighted by the loss: Bloch-Bloch first, the corrected marginals late

[scripts/paper5_fisher_split.py](../../scripts/paper5_fisher_split.py) splits the step from
`factored` (f) to Bayes (b), Δ = log b − log f, into parts and fits the model's step δ = log m − log f
to them in the Fisher metric at f (‖u‖² = Σ_x f(x) u(x)², averaged over contexts; near f, KL is half
a squared length).

Terms: the *joint belief* is the distribution over all five hidden states at once (243 states; in the
tables each Bloch Walk's belief is written as its next sub-token distribution, 432 cells). A factor's
*marginal* is its own belief with the other factors summed out: a distribution over a Mess3's 3
hidden states, or over a Bloch Walk's 4 next sub-tokens. The *exact marginals* are those of Bayes's
joint belief; the factored filter tracks its own five, close to but not equal to them. Either set,
multiplied and passed through the noisy channel, gives a next-token distribution; a product of
marginals carries no correlations between factors, which the pair parts add back.

The parts, from the exact tables of the joint belief:

- **first order**: the product of the exact factor marginals instead of the factored filter's. The
  factored filter updates exactly on each token (using all factors, e.g. for how likely the token was
  noise) and then keeps only the factor marginals, so it drops the correlations between factors. Its
  marginals miss how those correlations, left by earlier tokens, move each marginal when the next
  token arrives. This part is cross-factor information too, carried by the marginals.
- **one per pair type**: max-ent table with all exact marginals plus that type's pairwise marginals,
  minus the product of the marginals.

Bayes lies in the span of the parts (residual ≤ 0.3% of the gap in every run). The pair types overlap
a little (correlations ≤ 0.18), so Bayes's own coefficients β are 0.81-1.00; each part's fraction is
c / β, 0 = not taken, 1 = taken as far as Bayes takes it. As for φ, the fractions read as positions
only while the orthogonal error is below ~5x the gap (drawn bold). Weights exist at 3 checkpoints per
decade, so crossing steps are coarse (factor ~2).

Size of each part, ½‖βΔ‖² as a share of the gap (86-100% together; the rest is the overlap of the
pair types):

| run | gap | first order | Bloch-Bloch | Mess3-Bloch | Mess3-Mess3 |
|---|---|---|---|---|---|
| 3M+2B eps 0.5 | 1.2e-4 | 22% | 23% | 37% | 4% |
| 3M+2B eps 0.02 | 5.5e-5 | 63% | 31% | 4% | 0.2% |
| 1M+2B eps 0.5 | 7.2e-5 | 23% | 48% | 20% | - |
| 2B eps 0.5, beta 3 → 1.25 | 4.6e-5 → 1.4e-3 | 22% → 11% | 75% → 90% | - | - |
| 2B eps 0.2, beta 3 → 1.5 | 2.2e-4 → 2.1e-3 | 49% → 28% | 48% → 71% | - | - |
| 3M / 5M eps 0.5 | 5.2e-6 / 1.8e-5 | 13% | - | - | 87% / 86% |

So "the factored gap is ≥ 99% pairwise" (section 1) holds only for the gap left by the exact
marginals; the marginal correction is 11-63% of the whole gap, largest at small eps.

Where each part first passes 0.5 (both seeds; * = orthogonal error still above 5x the gap there), and
the fractions at the last checkpoint (mean of seeds; seeds within 0.04, except Bloch-Bloch at eps 0.02,
0.62 / 0.52):

| run | Bloch-Bloch | Mess3-Bloch | Mess3-Mess3 | first order | last checkpoint: BB / MB / MM / first |
|---|---|---|---|---|---|
| 3M+2B eps 0.5 | 13k | 59k | - | 118k | 0.92 / 0.77 / 0.35 / 0.69 (250k) |
| 1M+2B eps 0.5 | 5-10k* | 21k | | 100k | 0.87 / 0.79 / - / 0.59 (100k) |
| 2B eps 0.5 | 1-2k* | | | 100k | 0.91 / - / - / 0.61 (100k) |
| 2B b3 eps 0.2 | 5.6k* | | | 50k | 0.82 / - / - / 0.60 (50k) |
| 3M+2B eps 0.02 | 400k* | - | - | 190k* | 0.57 / −0.78 / −0.65 / 0.70 (400k) |

![per-pair-type fractions, 3M+2B at eps 0.5](0.5/fisher_split.png)

- **The pair types come in the same order as in the probes, now weighted by the loss and read from
  the output**: Bloch-Bloch, then Mess3-Bloch, then Mess3-Mess3 (3M+2B at eps 0.5).
- **With one Mess3 factor, Bloch-Bloch also comes first.** It leads from ~5k steps (0.48 vs 0.35 at
  4.7k, 0.71 vs 0.57 at 21k). The probes' R² had Mess3-Bloch ahead; that was the size effect of
  section 4.
- **The corrected marginals come late at eps 0.5 and 0.2**: after Bloch-Bloch (and Mess3-Bloch) in
  every run, passing 0.5 at 50-120k steps in the runs above and at 0.7-12k in the β and gap sweeps
  with larger gaps (b2.5 at eps 0.5 not by 20k). At eps 0.02, where they are 63% of the gap, they lead
  Bloch-Bloch (0.70 vs 0.57 at 400k), but that run never gets its orthogonal error below 5x the gap
  (6.5x at 400k). Mess3-Bloch and Mess3-Mess3 stay negative there, at 4% and 0.2% of the gap.
- **Why the corrected marginals are late: in Bayes they are built from the previous token's pair
  correlations.** The factored filter's update on each token is exact, so its marginals already use
  all factors for that token (how likely it was noise). What it drops are the correlations: Bayes keeps
  open whether the last token was genuine (every factor moved) or noise (none moved), a shared
  uncertainty that is the pair parts. The next token settles it for all factors at once: if the
  Bloch Walks' parts of it fit "genuine", the Mess3 marginals move towards their "genuine" reading
  too. [scripts/paper5_memory_depth.py](../../scripts/paper5_memory_depth.py) measures this in the
  exact filter (no model): start from the factored belief k tokens back and update the joint belief
  exactly on the last k tokens. At eps 0.5 the last token alone gives 85-97% of each pair part and
  exactly 0 of the first-order part, which needs the 2nd-4th last tokens (0.64 at k = 2, 0.92 at 3).
  At smaller eps all of it reaches further back (eps 0.02: first order half at ~5 tokens, Bloch-Bloch
  at ~2). For the model, the pair parts are a function of the last token and the factor beliefs just
  before it; the corrected marginals need that same quantity one token earlier, combined with the
  current token, a further step on top of it. That fits the order at eps 0.5 and 0.2, but says
  nothing about how much later; and at eps 0.02, where the first-order part reaches furthest back,
  the model still takes it first (where it is 63% of the gap and nothing is reliably read).
  ![memory depth of each part, exact filter](memory_depth.png)

  The same, row by row ([scripts/paper5_noise_surprise.py](../../scripts/paper5_noise_surprise.py)
  `--exact`, 9000 rows of the training context, no model). With g = P(last token genuine) and d_i
  a factor's marginal in the genuine minus the noise reading, the last token leaves a covariance
  g (1 − g) d_i d_jᵀ between factors; r = how much the last token revises whether the token before
  was genuine, which shifts each marginal by r d_i. Spearman correlation of each part's per-row size
  with the size of these two:

  | run | pair parts (BB, MB) vs covariance | first order vs covariance | first order vs revision shift | pair parts vs revision shift |
  |---|---|---|---|---|
  | 3M+2B eps 0.5 | 0.77, 0.78 | −0.22 | 0.53 | 0.11, 0.12 |
  | 1M+2B eps 0.5 | 0.79, 0.73 | −0.27 | 0.46 | 0.14, 0.06 |
  | 3M+2B eps 0.02 | 0.77, 0.77 | 0.27 | 0.34 | 0.06, −0.04 |

  So the pair parts go with the last token's covariance and the corrected marginals with the
  revision of the token before, not the other way round; the revision explains the corrected
  marginals only in part, as tokens further back contribute too. Mess3-Mess3 (4% of the gap) follows
  neither at eps 0.5. Whether the model represents g and r, and when, is what the probes of the same
  script measure (GPU, checkpoints; see Reproduce): if r becomes readable only when the first-order
  part is taken, computing the revision is the bottleneck; if it is readable earlier, applying it is.

  Probe results (affine probes from the residual stream, held-out R²; step where R² first passes 0.5
  from the final layer, all layers concatenated in brackets, and the value at the last checkpoint;
  the last three columns are the output fractions of the table above):

  | run | g | g_prev | shift (end, final / concat) | corr1 (end, final / concat) | Bloch-Bloch | Mess3-Bloch | first order |
  |---|---|---|---|---|---|---|---|
  | 3M+2B eps 0.5 | 13k [6.3k], 0.93 | 250k [59k], 0.67 | 0.21 / 0.37 | 0.04 / 0.19 | 13k | 59k | 118k |
  | 1M+2B eps 0.5 | 4.7k [2.1k], 0.93 | 100k [21k], 0.75 | 0.31 / 0.54 | 0.17 / 0.40 | 5-10k* | 21k | 100k |
  | 2B eps 0.5 | 4.7k [2.1k], 0.95 | 47k [47k], 0.71 | 0.42 / 0.69 | 0.43 / 0.62 | 1-2k* | - | 100k |
  | 2B b3 eps 0.2 | 1.3k [0.7k], 0.89 | 24k [2.8k], 0.66 | 0.30 / 0.58 | 0.25 / 0.51 | 5.6k* | - | 50k |
  | 2B b1.5 eps 0.2 | 0.7k [0.3k], 0.95 | 24k [2.8k], 0.69 | 0.53 / 0.77 | 0.10 / 0.43 | 0.2k | - | 0.7k |
  | 2B b1.25 eps 0.5 | 0.4k [0.2k], 0.91 | never (0.35) [9.5k] | 0.50 / 0.79 | 0.16 / 0.50 | 0.1k | - | 1k |
  | 3M+2B eps 0.02 | 4.3k [1.9k], 0.79 | 400k [40k], 0.53 | 0.18 / 0.30 | 0.03 / 0.22 | 400k* | - | 190k* |

  ![noise-surprise probes, 3M+2B at eps 0.5](0.5/noise_surprise.png)

  - **The model tracks whether the last token was noise, early.** g is readable to R² 0.8-0.95 in
    every noisy run. In 3M+2B at eps 0.5 it passes 0.5 at the same checkpoint as the Bloch-Bloch part
    (13k); in the Bloch-only runs the Bloch-Bloch part comes a little before g is linearly readable
    (2B: 1-2k vs 2.1-4.7k), so the pair parts do not wait for a linear g.
  - **r adds nothing here: it is g in disguise.** In the exact filter r is 90% linear in g at eps
    0.5 (3M+2B), 95-98% with fewer factors and 72% at eps 0.02 (the last token is usually genuine
    when it also confirms the one before), and its probe curve lies on g's. So these probes do not say
    when the revision is computed; that needs the part of r not explained by g.
  - **Whether the token before was genuine reaches the current position late.** g_prev, readable at
    position t, passes 0.5 at 59k (all layers) / 250k (final) in 3M+2B and 21k / 100k in 1M+2B, in the
    same window as Mess3-Bloch and the corrected marginals. But in the gap and β sweeps the corrected
    marginals are taken at 0.7-12k, well before g_prev is readable from the final layer, so holding
    g_prev is not what they need.
  - **The corrections themselves are not linearly readable.** The revision shift and corr1 stay below
    R² 0.5 from the final layer in every run (≤ 0.8 / 0.6 from all layers), even where the output
    has taken 0.6-0.9 of the first-order part. This is a weak negative: corr1 is only 0.3% of the
    variance of the marginals' order-1 coordinates (0.01% at eps 0.02), less than the error of a
    0.99-R² readout of the marginals themselves (marg1), and R² weights all coordinates equally while
    the output fractions weight them by the loss.

  - **g_prev is computed early and moved late, by block 2.** g_prev at position t is exactly g at
    position t-1, so [scripts/paper5_gprev_layers.py](../../scripts/paper5_gprev_layers.py) probes the
    same number at both positions, per layer. At t-1 it is readable exactly when g is (13k in 3M+2B at
    eps 0.5, at the same checkpoint as g in every noisy run); at t it passes 0.5 only at 250k (after
    blocks 2-4), 100k in 1M+2B, 47k in 2B, 24k in the eps 0.2 gap runs, and never by 20k in the β
    sweep (0.2-0.35 from single layers at the end). After block 1 it is absent at t (R² ≤ 0.02 at the
    end in every noisy run) while g is already readable there at t-1 (0.65-0.85); after blocks 2, 3 and
    4 it is equally readable (0.66 / 0.67 / 0.67 at the end of 3M+2B). So block 1 computes g, block
    2 moves it one position forward, and nothing later adds to or erases it; the depth of the model
    is not what delays it. *How* block 2 moves it the probes do not say: only its attention moves
    anything between positions, but it may copy g where block 1 wrote it at t-1, or bring over
    ingredients (the token x_t-1, the beliefs before it) from which block 2's MLP recomputes g_prev
    at t. [scripts/paper5_gprev_route.py](../../scripts/paper5_gprev_route.py) separates the two by
    probing inside block 2 (after its attention, before its MLP) and by patching: g removed or
    swapped at t-1 before block 2, and the attention edge t → t-1 cut (t → t-2 as a control). It is
    a copy (next bullet).
  - **Block 2's attention copies the linear g from t-1.** Numbers at the last checkpoint, eps 0.5
    and the eps 0.2 gap runs unless stated (grid: [grids/gprev_route.png](grids/gprev_route.png)):
    - *The attention delivers it, the MLP adds little.* g_prev at t is as readable right after block
      2's attention as after its MLP (3M+2B 0.66 / 0.66, 1M+2B 0.75 / 0.74, 2B 0.64 / 0.70, gap b1.5 /
      b2 / b3 0.67 / 0.64, 0.71 / 0.72, 0.48 / 0.55). Block 2's heads put 0.47-0.79 of their weight on
      t-1 (0.30-0.45 in the β sweep; about 0.2 at initialisation), and that weight rises while the
      copy forms.
    - *What is moved is g's own direction.* Removing g at t-1 before block 2 (set to its mean along
      its pattern direction) drops g_prev after the attention to R² ≤ 0.11 in every one of these
      runs. Putting in another row's g drives it below 0 (the probe then reads the other row's
      value). A random edit of the same size leaves it (≤ 0.07 lower). The transfer slope (change of
      g_prev read at t per unit of g written at t-1) is 0.62-0.87 after the attention, against
      ≤ 0.15 for the random edit. That is at least the probe's R² there, which is what a full copy
      gives through an affine probe (for a one-dimensional code the probe's in-sample slope along it
      equals its R²).
    - *Along the one edge.* Cutting block 2's attention from t to t-1 takes g_prev at t below 0
      (−0.12 to −0.89 after the attention) in every noisy eps 0.5 / 0.2 run. Cutting t → t-2 leaves
      it within 0.05 (within 0.12 in the β sweep, where it is weak anyway).
    - *The MLP rebuilds a little.* With g removed at t-1, the stream after block 2's MLP regains part
      of g_prev (3M+2B −0.04 → 0.12, 2B 0.03 → 0.35, b3 −0.08 → 0.34). This is a second, minor
      route from what else the attention brings.
    - *The copy forms gradually, and in the fast runs it is visible in the attention's output
      first.* The attention output alone passes R² 0.5 at 5.6k (b2), 12k (b1.5) and 47k (1M+2B),
      against 24k, 24k and 100k from the stream after block 2. In the β sweep it ends at 0.39-0.58,
      against 0.14-0.33 from the stream after it. There the attention writes g_prev into directions
      the stream already uses, where a linear probe of the sum cannot separate it. So part of the
      lateness of g_prev in the stream is how it is written, not when. In 3M+2B the two rise together
      (0.36 / 0.35 at 59k).
    - *The output uses it for a small part of the corrected marginals.* Removing g at t-1 lowers the
      first-order fraction at t by 0.11 in 3M+2B (of 0.69 taken; random edit 0.03), by 0.06 and 0.05
      in 1M+2B and 2B (of 0.60; random ≤ 0.01), by 0.02-0.05 in the gap runs, by 0.01-0.02 in the β
      sweep and by 0.07 at eps 0.02. The pair parts change by ≤ 0.03 and the KL by ×1.01-1.16. The
      loss grows with the copy over training (3M+2B: 0.003 at 13k, 0.04 at 59k, 0.11 at 250k). So
      most of the first-order part is taken without the copy, as "The first-order part does not wait
      for it" below suggests. Cutting the edge t → t-1 costs far more (first order −0.05 to −0.65, KL ×1.6-12), but it removes
      everything the attention brings from t-1, the token included, so it is not specific to g.
    - *Exceptions.* At eps 0.02, part of g_prev is already at t before block 2 (R² 0.28) and survives
      the removal (0.22), and only the rest is copied (slope 0.32). In the Mess3-only plateau runs
      and the unigram runs nothing is copied: slope ≤ 0.03, no edit changes anything, and block 2's
      weight on t-1 is ≤ 0.25. In unigram/2B, g_prev is readable at t before block 2 (0.63), from
      the skewed noise tokens themselves. That all layers together pass 0.5 earlier (59k vs 250k) does not point to
    a layer that holds more: no single layer does, so it comes from combining 600 features, part of
    which may be probe capacity.
  - **It is neither the tokens nor g.** The one-hot code of the last two tokens gives R² ≤ 0 for
    g_prev in every noisy run, and g_prev minus its fit on g is as readable as g_prev itself (the two
    are nearly uncorrelated). r minus its fit on g stays below 0.36 from any single layer (0.05-0.22 in
    the β sweep): beyond g, the revision is not linearly present.
  - **The first-order part does not wait for it.** Where the first-order fraction passes 0.5, g_prev
    at t is at R² 0.07-0.13 from single layers in the β sweep and b1.5 at eps 0.2 (0.33-0.47 all
    layers), but 0.47-0.75 in the slow runs (3M+2B, 1M+2B, 2B at eps 0.5, b2 and b3 at eps 0.2). So the
    model takes the corrected marginals without a linear copy of g_prev where they are large, and the
    copy appears late and slowly, as if it were made only when little else is left to fit. Grid:
    [grids/gprev_layers.png](grids/gprev_layers.png).

  So the probes confirm the first half of the explanation (the model computes whether the last token
  was noise early, with the Bloch-Bloch pairs) and leave the second open. All runs:
  [grids/noise_surprise.png](grids/noise_surprise.png). The same R² of g, g_prev, marg1 and corr1 under
  the KL to each reference predictor, on one step axis (dotted verticals: final-layer R² first ≥ 0.5):
  [grids/noise_surprise_kl.png](grids/noise_surprise_kl.png).

  On that common axis the steps where the model passes a reference line up with the probe curves
  ([scripts/paper5_kl_crossings.py](../../scripts/paper5_kl_crossings.py), all runs in
  [kl_crossings.csv](kl_crossings.csv); R² interpolated in log step between checkpoints):

  | run | better than `last_token` from | g R² there (final / concat) | clearly closer to Bayes than `factored` from | g R² there (final) |
  |---|---|---|---|---|
  | 0.5 (3M+2B) | 6.6k | 0.41 / 0.58 | 69k | 0.85 |
  | escape/1M+2B | 4.5k | 0.56 / 0.68 | 34k | 0.86 |
  | escape/2B | 3.4k | 0.52 / 0.71 | 27k | 0.87 |
  | gap b2 / b3 (eps 0.2) | 0.4k / 0.7k | 0.38 / 0.37 (final) | 2.9k / 32k | 0.73 / 0.87 |
  | β 2 / 2.5 | 1.5k / 2.5k | 0.63 / 0.60 (final) | 1.9k / 9k | 0.70 / 0.82 |
  | eps 0.02 | 1.0k | 0.32 / 0.42 | 235k (never by the 0.9 margin) | 0.76 |
  | plateau/3M | 0.4k | 0.13 / 0.33 | – | – |

  "Better than" is the last crossing of KL(bayes‖model) below KL(ref‖model); "clearly closer" asks for
  KL to Bayes below 0.9 × KL to `factored` from then on. Without the margin, β 1.25/1.5 and gap b1.5
  cross `factored` at about 100 steps with g at 0.15, but there Bayes and `factored` hardly differ and
  the crossing is noise between two nearly equal curves.

  - *The model beats `last_token` about when g becomes readable* (final-layer R² 0.37–0.63, concat
    0.56–0.77 in the eps 0.2–0.5 runs; not at eps 0.02, 0.32, or in plateau/3M, 0.13). Beating
    `last_token` means weighing the last token against what the history predicted, and
    g = a·p_clean(x)/p_noisy(x) is that comparison.
  - *The model overtakes `factored` when g is well read*, R² 0.70–0.87 in every run where the two
    references really differ. Overtaking `factored` means taking the pair parts, which scale with
    g(1 − g). In 3M+2B this is also the window of the Mess3-Bloch part (59k).
  - *Leaving the unigram phase* (first step after the minimum of KL(unigram‖model) where it is 3× that
    minimum) comes with the steep rise of marg1. In the 5-factor runs concat marg1 is about 0.5 there
    (0.51 in 0.5, 0.53 in unigram/3M+2B, 0.39 at the low learning rate), final about 0.3; in plateau/5M
    0.86. With Bloch Walks only, marg1 is 0.8–0.85 already at step 0: their beliefs depend mostly on the
    last token, which the embedding gives for free.

  Two caveats. R² levels are not strictly comparable across runs, since how hard g is to read depends
  on how much it varies (at eps 0.02 it is nearly always about 1); what is robust is the timing, each
  event in the loss falling in the steep rise of its probe curve. And g's R² rises steadily for a long
  time, so some event matches almost any level of it: the coincidences hold across sweeps that move
  the events by 30×, which is suggestive, but they do not show that g is the bottleneck.

  *Is g the bottleneck? Patching it in.*
  [scripts/paper5_g_patch.py](../../scripts/paper5_g_patch.py) fits the g probe at every residual
  stage and checkpoint on training sequences, then edits the stream of held-out sequences so that the
  probe reads a chosen value, and splits the patched output into the fisher_split parts. Edits: the
  exact g, g set to its mean (is it used?), and two controls, g of other rows and an edit of the same
  size along a random direction. Two directions: the one along which g varies in the stream
  ("pattern", S w) and the probe's own weights w. Patched at every position with t ≥ 2, or only at the
  one whose output is read. 3M+2B at eps 0.5, 2 seeds (they agree within 0.06). The table gives no
  R² values: every number is a fraction of a part of the step from `factored` to Bayes in the model's
  output, as in fisher_split (0 = predicts like `factored` there, 1 = like Bayes, below 0 = on the far
  side of `factored`). The patch columns give the change in that fraction (patched − unpatched), the
  last column KL(bayes ‖ model) patched over unpatched. R² enters only through the probe that defines
  the edit.


  | step | fraction taken, unpatched: first order / Bloch-Bloch / Mess3-Bloch | change in fraction, exact g after block 1 | change in fraction, g removed (mean) after block 1 | KL patched / unpatched (exact, removed) |
  |---|---|---|---|---|
  | 6.3k | −0.34 / −0.15 / −0.43 | +0.01 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 1.02, 1.01 |
  | 13k | −0.18 / +0.58 / −0.38 | +0.09 / +0.01 / 0.00 | −0.10 / −0.02 / 0.00 | 0.97, 1.04 |
  | 28k | +0.19 / +0.82 / +0.13 | +0.28 / +0.03 / +0.01 | −0.40 / −0.12 / −0.04 | 0.93, 1.20 |
  | 59k | +0.36 / +0.79 / +0.58 | +0.26 / +0.03 / +0.02 | −0.48 / −0.12 / −0.06 | 0.96, 1.30 |
  | 250k | +0.69 / +0.91 / +0.78 | +0.18 / +0.03 / +0.01 | −0.54 / −0.11 / −0.05 | 1.01, 1.35 |

  - *The model reads g along the pattern direction only, and only from about 13k on.* Along the
    probe's weights no edit changes any fraction by more than 0.03 at any checkpoint. Along the pattern
    direction, before 13k no edit changes anything by more than 0.01, while Bloch-Bloch goes from −0.45
    to +0.58 (3k to 13k) and g is already readable (R² 0.23-0.37 at 6k).
  - *g is not the bottleneck of the pair parts.* The exact g adds at most 0.03 to Bloch-Bloch or
    Mess3-Bloch at any checkpoint and stage, also at 28k, where Mess3-Bloch is at 0.13 and rising.
    Removing g costs Bloch-Bloch only 0.12 of its 0.8-0.9. So the pair parts are learned before the
    model reads g along this direction, and they use it, if at all, in another form. As said above,
    that half of the test is weak.
  - *g carries the corrected marginals, and its precision limits them.* Removing g after block 1 undoes
    0.40-0.54 of the first-order fraction (KL +20 to +35%); g of other rows does the same. (The random
    control is sized like the exact edit, so it checks that one: it moves at most 0.05. The control
    sized like the removal, `random_mean`, costs 0.01/0.09/0.14/0.20 of first order at 13k/28k/59k/250k
    and raises KL ×1.01/1.10/1.21/1.32: so about two thirds of the first-order loss is specific to g,
    but most of the KL rise is what any edit of that size does. The KL split in the figures shows it:
    removing g adds +16% of KL along the step at 250k, the random edit +4%; both add about +20%
    orthogonal error.) The exact g adds +0.28 at 28k (0.19 → 0.47, KL −7%) and +0.18 at the end. This is
    the revision the corrected marginals need: r, how much the last token revises whether the one before
    was noise, is 90% linear in g. Patching only the position read gives the same numbers as patching
    every position up to 59k (within 0.03); at 250k it removes 0.43 of the 0.54, the rest comes from g
    at earlier positions. So the model uses mainly g at t itself, not its copy at t+1 (g_prev), which
    fits the first-order part not waiting for g_prev. Later stages matter less: removing g after
    blocks 2-4 costs 0.2-0.3, the exact g there adds 0.04-0.12.
  - *So the corrected marginals are late twice over:* the model has nothing that reads g for them
    before about 13k, and after that they are held back by how precisely block 1 computes g.

  The embeddings are left out of the figures: g is not readable there (R² −0.01), so the edit is
  huge and the random edit of the same size is just as destructive. Figures:
  [0.5/g_patch_all.png](0.5/g_patch_all.png), [0.5/g_patch_here.png](0.5/g_patch_here.png); summary
  [0.5/g_patch_summary.json](0.5/g_patch_summary.json).

  *All runs.* The same patching in every noisy run, after block 1 (where the edits act most in every
  run), along the pattern direction, every position patched, mean over the 2 seeds, at the last
  checkpoint unless said. Again no R²: "taken" is a fraction of the first-order part of the step from
  `factored` to Bayes, the Δ columns are changes in such fractions (patched − unpatched; in brackets the
  largest over the checkpoints where the probe reads g with R² ≥ 0.1). "pairs" is the largest loss or
  gain of any pair part at any stage and checkpoint where g is readable. First use: the first
  checkpoint where removing g lowers the first-order fraction by more than 0.05. KL is KL(bayes ‖ model)
  patched / unpatched; in brackets the share of the added KL that is error orthogonal to every part of
  the step (fisher_split's orthogonal error). t_LT: when the model beats `last_token`
  ([kl_crossings.csv](kl_crossings.csv)). Table: [g_patch_runs.csv](g_patch_runs.csv); grids
  [grids/g_patch_all.png](grids/g_patch_all.png), [grids/g_patch_here.png](grids/g_patch_here.png).

  | run (steps) | t_LT | first use | first order taken | Δ, g removed: first order / pairs | Δ, exact g: first order / pairs | KL, g removed (orthogonal) | KL, exact g |
  |---|---|---|---|---|---|---|---|
  | 0.5, 3M+2B (250k) | 6.6k | 13k | 0.69 | −0.54 / −0.12 | +0.18 (+0.28) / +0.03 | 1.35 (0.54) | 1.01 |
  | escape/1M+2B (100k) | 4.5k | 21k | 0.60 | −0.32 (−0.38) / −0.09 | +0.10 (+0.14) / +0.01 | 1.22 (0.53) | 0.97 |
  | escape/2B (100k) | 3.4k | 21k | 0.60 | −0.20 (−0.24) / −0.06 | +0.05 (+0.07) / +0.01 | 1.19 (0.65) | 0.96 |
  | beta_eps0.5/b1.25 (20k) | 0.36k | 4.3k | 0.87 | −0.14 / −0.01 | +0.08 / 0.00 | 1.97 (0.95) | 0.92 |
  | beta_eps0.5/b1.5 (20k) | 0.67k | 9.5k | 0.81 | −0.11 / −0.01 | +0.07 / 0.00 | 1.60 (0.94) | 0.91 |
  | beta_eps0.5/b2 (20k) | 1.5k | 9.5k | 0.64 | −0.14 / −0.03 | +0.05 / +0.01 | 1.16 (0.75) | 0.94 |
  | beta_eps0.5/b2.5 (20k) | 2.5k | 20k | 0.42 | −0.13 / −0.04 | +0.04 / 0.00 | 1.07 (0.50) | 0.96 |
  | gap/b1.5_eps0.2 (50k) | 0.36k | 50k | 0.92 | −0.05 / 0.00 | 0.00 (+0.02) / +0.01 | 1.62 (0.97) | 1.02 |
  | gap/b2_eps0.2 (50k) | 0.40k | 2.8k | 0.83 | −0.09 / −0.03 | +0.01 (+0.02) / +0.01 | 1.49 (0.91) | 1.04 |
  | gap/b3_eps0.2 (50k) | 0.65k | 2.8k | 0.59 | −0.09 / −0.02 | +0.04 (+0.05) / +0.01 | 1.08 (0.67) | 1.00 |
  | plateau/3M (20k) | 0.38k | 4.3k | 0.29 | −0.09 / −0.01 | +0.06 / 0.00 | 1.01 | 1.00 |
  | plateau/5M (20k) | 2.7k | 4.3k | 0.26 | −0.14 / 0.00 | +0.10 / 0.00 | 1.03 | 0.99 |
  | unigram/2B (3k) | 2.5k | – | −0.18 | −0.01 / −0.06 | +0.01 / +0.03 | 1.23 (1.00) | 1.02 |
  | unigram/3M+2B (3k) | – | – | −0.26 | 0.00 / −0.02 | 0.00 / +0.07 at step 0 | 1.00 | 1.00 |
  | unigram/3M+2B_lowlr (12k) | – | – | −0.19 | 0.00 / −0.02 | +0.01 / +0.07 at step 0 | 1.01 | 0.99 |
  | 0.02, 3M+2B (400k) | 1.0k | (1.9k) | 0.67 | (−0.20 / −0.10) | (+0.29 (+0.34) / +0.04) | 1.24 (0.92) | 1.23 |

  - *In every run g carries part of the corrected marginals and is not the pair parts' bottleneck.*
    The exact g adds at most 0.04 to any pair part at any readable stage and checkpoint (0.07 in the
    unigram runs, at step 0); removing it costs them at most 0.12.
  - *The more factors, the more of the first-order part goes through g.* Removing g at the end
    costs 0.54 in 3M+2B, 0.32 in 1M+2B and 0.20 in 2B (escape, 100k), 0.11-0.14 in the 2B runs at
    eps 0.5 (20k), 0.05-0.09 at eps 0.2, 0.09-0.14 with Mess3 only. As a share of what the model has
    taken (removed / taken, eps 0.5): 2 factors 0.14-0.33, 3 factors 0.32 (3M) and 0.53 (1M+2B),
    5 factors 0.52 (5M) and 0.78 (3M+2B). The share also grows with training (2B: 0.14-0.30 at 20k,
    0.33 at 100k), and the Mess3-only runs stop at 20k on the plateau, so Mess3 versus Bloch at the
    same number of factors is not separated. A hypothesis: the revision the corrected marginals need
    depends on the evidence of every factor about whether the token was noise, which adds up in log
    odds and enters through a sigmoid (g). With 2 factors the correction for one factor is a function
    of the other's token alone, which the model can learn directly; with 5 a pooled scalar is the
    cheap route.
  - *The model starts using g after it beats `last_token`, not at that point.* First use is 2-20× after
    t_LT (gap/b1.5 only at 50k). The effect then grows until the end of every run; in the 20k and 50k
    runs it is largest at the last checkpoint. At t_LT removing g changes KL by at most 4% in every
    run except unigram/2B. So R²(g) ≈ 0.5 at t_LT (above) does not mark where the model starts
    reading g along this direction.
  - *With Bloch Walks only, g is used mainly for what `factored` already does.* In beta b1.25/b1.5 and
    gap b1.5/b2 removing g raises KL 1.5-2× but moves no fraction by more than 0.14: 0.91-0.97 of the
    added KL is orthogonal to the step to Bayes. The factored filter's own update weighs the genuine and
    noise readings by g, so matching `factored` already needs g. This use starts early (KL ratio
    1.03-1.12 by 0.4-1.3k steps, near t_LT). In unigram/2B, which leaves the unigram phase at ~170
    steps, removing g raises KL from about 160 steps on (1.08), to 1.23 at 3k, all of it orthogonal.
    This use is specific: the random edit sized like the removal adds 0.04-0.14 of the KL as
    orthogonal error where removing g adds 0.44-0.92 (b1.25, b1.5, gap b1.5, b2; at b2, b2.5 and gap
    b3 both are small). With Mess3 and Bloch (0.5, 1M+2B) and in escape/2B it is not: there the
    orthogonal error removing g adds (+12 to +19% of KL) is what the random edit adds too (+13 to
    +27%), and what is specific to g is the error along the step (+7 to +16% against +1 to +4%), i.e.
    the corrected marginals. The 5-factor unigram runs end before (3k) or soon after (12k, leaving the
    phase at 4.5k) the unigram phase and do not use g at all (KL ≤ 1.01), though it is readable with
    R² 0.75-0.8 by their end.
  - *The exact g helps where removing it hurts:* +0.05 to +0.10 of first order at the end (0.18 in
    3M+2B), and in the 2B runs at eps 0.5 it lowers KL by 4-9%. That much of what is left there is due to
    how imprecisely block 1 computes g.
  - *Which position goes with the noise level.* Patching only the position read gives 0.77-0.99 of
    the removal effect in every eps 0.5 run, but 0.30 at eps 0.02 and 0.08-0.40 in the gap runs
    (eps 0.2): at low noise g is used mostly through earlier positions, i.e. as g_prev. A hypothesis:
    the corrected marginal at t needs r, how much x_t revises whether x_(t-1) was genuine,
    r = g'(1 − g')(p_A − p_N)/p, with g' = g at t−1 and p_A, p_N the probabilities of x_t after the
    genuine and noise readings of x_(t-1). At eps 0.5, g' is spread over the middle and g'(1 − g')
    varies little, so r varies mostly with x_t (with g). At low noise g' is near 1 except after a
    surprising token, so r is near 0 unless x_(t-1) was ambiguous, and varies mostly with g'.
    Test: per run, regress r in the exact filter on g'(1 − g') and on the x_t term.
  - *Controls.* The random control, sized like the exact edit, moves no part by more than 0.05 except
    at eps 0.02: there it moves first order by up to 0.27, as much as the exact edit, and it has the
    same sign. g is nearly always about 1 at eps 0.02, so that run's numbers (in brackets in the table)
    say nothing. The control sized like the removal (`random_mean`; columns random_removed and
    kl_random_removed of [g_patch_runs.csv](g_patch_runs.csv)) costs at most 0.04 of first order except
    in 0.5 (0.20 of 0.54), but raises KL by ×1.10-1.32 in 0.5, 1M+2B, escape/2B, eps 0.02 and gap
    b1.5/b2, about as much as removing g in the first four. So the KL ratios of the removal are
    specific to g only in the Bloch-only runs; elsewhere read the fractions and the error along the
    step. The figures now split the added KL into error along the step to Bayes and orthogonal
    error, each as a share of the unpatched KL, for every edit; their top row shows the unpatched
    model's KL and its two parts (late in training almost all of it is orthogonal).

  *Testing the two hypotheses.* [scripts/paper5_g_exact.py](../../scripts/paper5_g_exact.py) checks
  both in the exact filter of each run's process (no model; [g_exact.csv](g_exact.csv),
  [g_exact.png](g_exact.png)). [scripts/paper5_g_mediation.py](../../scripts/paper5_g_mediation.py) tests
  pooling in the models (GPU): it changes only factor j's part of the last token and
  measures how much of the change in factor i's prediction goes away when g is clamped to its
  original reading after a block (along the pattern direction; control: a random edit of the same
  size). Reference: the same share in the exact filter, with g held in its update. The hypothesis
  predicts that the share grows with the number of factors: 3M should match 1M+2B (3 factors); 3M
  below 1M+2B would point to Mess3 versus Bloch instead (but 3M stops at 20k on the plateau).
  - *Which position, in the exact filter.* r is mostly a function of g at t in every run: held-out R²
    0.83-0.98 at eps 0.2-0.5, 0.70 at eps 0.02. What g' adds to it grows as the noise falls: at most
    0.05 at eps 0.5, 0.04-0.09 at eps 0.2, 0.17 at eps 0.02; likewise the share of the variance of
    log|r| that comes from log g'(1 − g') (weighted by r²): at most 0.06, 0.14-0.31, 0.34. So the
    direction is as predicted, but at eps 0.2 the exact r still depends mainly on x_t. This explains
    some extra use of g' at low noise, not that patching only the read position gives just 0.08-0.40
    of the removal there (a ratio of small changes, −0.05 to −0.09).
  - *Pooling, in the exact filter: the premise holds for g(1 − g), not for g or r.* For factor i,
    the best sum of pairwise functions of (l_i, l_j) (l_j = log of factor j's prediction of its part
    of the token; logit g is nearly their sum) rebuilds g itself in every run (held-out R² 0.91-0.98;
    even a sum of single-factor terms gives 0.89-0.99), and r with g' (0.83-0.96), with no drop from
    2 to 5 factors. It does not rebuild g(1 − g), the weight of the covariance a token leaves (and,
    as g'(1 − g'), the size of the next revision): pairs give 0.80-0.97 with 2 factors, 0.72-0.78
    with 3, 0.45-0.50 with 5 (eps 0.5); single terms 0.77-0.99, 0.42, 0.14-0.27; one function of the
    summed evidence 0.84-0.94 throughout. g is a sigmoid of the summed evidence and nearly additive
    over its range; g(1 − g) is a bump in that sum, which pairs of factors cannot build when the sum
    has many terms. At eps 0.02 (g ≈ 1 almost always) pairs suffice for everything (0.83-0.90). In
    the unigram runs the noise is skewed over whole tokens, not per factor, so no per-factor
    evidence rebuilds g (0.1-0.2); they are left out here.
  - So pooling is needed for how uncertain the noise judgement is, not for the judgement itself.
    Whether the 5-factor models build g for that reason, and then also use it for the corrected
    marginals, is what the mediation test can show.

  *Pooling, in the models (mediation).* Share of the effect of factor j's part of the last token on
  factor i's prediction that goes away when g is clamped after block 1, over all pairs i ≠ j
  (weighted by the effect's size), at the last checkpoint and at its peak; "exact" is the same share
  in the exact filter with g held. Table: [g_mediation_runs.csv](g_mediation_runs.csv); figures
  `<run>/g_mediation.png`, grid [grids/g_mediation.png](grids/g_mediation.png).

  | run (steps) | factors | mediated by g, end (peak) | exact | model / exact |
  |---|---|---|---|---|
  | 0.5 (250k) | 3M+2B | 0.36 (0.41 at 59k) | 0.67 | 0.54 |
  | escape/1M+2B (100k) | 1M+2B | 0.26 (0.34 at 47k) | 0.64 | 0.40 |
  | escape/2B (100k) | 2B | 0.17 (0.25 at 47k) | 0.61 | 0.28 |
  | beta_eps0.5 b1.25 / b1.5 / b2 / b2.5 (20k) | 2B | 0.32 / 0.27 / 0.19 / 0.16 | 0.94 / 0.86 / 0.73 / 0.66 | 0.34 / 0.32 / 0.26 / 0.24 |
  | gap b1.5 / b2 / b3, eps 0.2 (50k) | 2B | 0.15 / 0.14 / 0.06 | 0.82 / 0.66 / 0.52 | 0.18 / 0.22 / 0.12 |
  | plateau/3M, 5M (20k) | 3M, 5M | 0.01, 0.02 | 0.86 | (effect 4.7×, 6.8× the exact one) |
  | 0.02 (400k) | 3M+2B | 0.10 (0.23 after block 3) | 0.41 | 0.25 |

  - *The test is specific:* the random edit of the same size changes no share by more than 0.01
    (unigram/2B 0.08).
  - *More factors, more through g, as the hypothesis predicts.* In the escape family (same training
    setup) the share at the end is 0.17 / 0.26 / 0.36 for 2B / 1M+2B / 3M+2B, 0.28 / 0.40 / 0.54 of
    the exact share; also at the peak (0.25 / 0.34 / 0.41) and at ~20-28k (0.08 / 0.22 / 0.33). The
    2B runs reach at most a third of the exact share (0.12-0.34; the beta runs still rising at 20k).
    One run each with 3 and 5 factors, so this is an ordering, not a law.
  - *3M versus 1M+2B stays open.* The Mess3-only runs route nothing through g (0.01-0.02), but on
    the plateau their cross-factor effect is 5-7× the exact one's size, so it is not Bayes-like and
    the test says nothing about them.
  - *It rises when g starts to be used and falls a little later.* The share rises when removing g
    starts to cost first order (0.5: 13-28k; 1M+2B: 10-21k; 2B: 21-47k) and falls after its peak
    (0.41 → 0.36, 0.34 → 0.26, 0.25 → 0.17): late in training more of the effect takes other routes.
  - *By pair type (0.5): least through g onto Mess3 factors.* Bloch ← Bloch 0.39, Bloch ← Mess3 0.40,
    Mess3 ← Bloch 0.33, Mess3 ← Mess3 0.20, whereas in the exact filter the effect onto Mess3 goes
    through g most (0.60 / 0.68 / 0.83 / 0.87).
  - *Where.* In 0.5 and 1M+2B clamping after any block gives about the same share (0.31-0.36,
    0.21-0.26); in the 2B runs block 1 gives the most, and in the gap runs blocks 3-4 give ~0: there
    g is used by block 2.
  - *The part outside g carries the corrected marginals, next to a rest Bayes does not have.* In the
    exact filter the part of the effect that does not go through g is the revision of x_(t-1), i.e.
    the corrected marginals (its size: 0.23-0.27 of the exact effect's in the escape runs). Projecting
    the model's effects per row onto the exact filter's two routes (in its metric; columns of
    [g_mediation_runs.csv](g_mediation_runs.csv), fourth panel of the figures):

    | run (block 1, end) | cosine with exact effect | exact g route carried by the g part (peak) | exact revision route carried outside g | rest outside g / exact revision size |
    |---|---|---|---|---|
    | 0.5, 3M+2B | 0.82 | 0.50 (0.70 at 28k) | 0.62 | 0.48 / 0.23 |
    | escape/1M+2B | 0.80 | 0.37 (0.55 at 47k) | 0.76 | 0.49 / 0.25 |
    | escape/2B | 0.82 | 0.25 (0.38 at 47k) | 0.90 | 0.53 / 0.27 |
    | beta_eps0.5 b1.25-b2.5 | 0.76-0.93 | 0.23-0.35 | 0.76-1.73 | 0.41-0.55 / 0.03-0.23 |
    | gap b1.5-b3 | 0.85-0.98 | 0.14-0.23 | 1.12-1.27 | 0.39-0.54 / 0.12-0.33 |
    | 0.02, 3M+2B | 0.55 | 0.65 | 0.96 | 1.78 / 0.45 |

    The revision route carried outside g tracks the first-order fraction over training: correlation
    0.92 over 73 checkpoints of 11 runs (slope 0.98; plateau and unigram runs left out), 0.79 with
    corr1's probe R² (concat), 0.59 (final layer). E.g. 0.5: 0.05 / 0.11 / 0.24 / 0.45 / 0.62 at
    13k / 28k / 59k / 118k / 250k, while first order goes −0.17 / 0.18 / 0.36 / 0.55 / 0.69. So the
    corrected marginals' route runs outside g, and the model learns it as it learns them; in the 2B
    runs with a small revision route it overshoots (coefficients above 1). Scatter of all checkpoints:
    [g_mediation_revision.png](g_mediation_revision.png) (data [g_mediation_revision.csv](g_mediation_revision.csv)).
    Within each run the two rise together (r 0.96-1.00), which alone says little, since anything that
    grows with training would; but the link is specific to first order: with the Bloch-Bloch fraction
    and the training progress (log step / log last step) held fixed, the partial correlation with
    the first-order fraction is 0.82, while Bloch-Bloch adds nothing once first order is known
    (−0.13). Across runs at the last checkpoint it is weaker (r 0.73, 11 runs): the Bloch-only runs at
    small β overshoot. The trajectories run about parallel to y = x (slope 0.57-2.15 within runs,
    0.98 pooled), most of them about 0.4 above it; 0.5 and 1M+2B run close to it. Next to it the part outside
    g holds a rest that is not along the revision route: it shrinks with training (0.5: 3.3 at 6k →
    0.48; 1M+2B 2.2 → 0.49; 2B 1.7 → 0.53; gap b2 0.74 → 0.39). This rest is not all non-Bayesian: it
    can hold the exact g route carried outside the linear g direction (next bullet). An earlier
    reading of the sizes alone (the part outside g is mostly not the corrected marginals) was wrong.
    The coefficients above 1 are small absolute excesses divided by a small revision route: the
    excess is +0.02 to +0.05 of the exact effect's size, and the part outside g is about as well
    aligned with the revision route in those runs as in the others (cosine 0.40-0.69 everywhere).
  - *The g part carries a quarter to a half of the exact g route, again ordered by the number of
    factors* (0.25 / 0.37 / 0.50 for 2B / 1M+2B / 3M+2B; the 2B beta and gap runs 0.14-0.35), and
    like the share it peaks and then falls. The rest of the g route is carried outside the g
    direction, as far as the stored inner products tell: the model's total effect regresses on the
    exact one with coefficient 0.73-0.98, of which the g part along the g route and the part outside
    g along the revision route account for only 0.25-0.46; the remaining cross terms, 0.43-0.69 of
    the exact effect, are 0.65-1.19 of the exact g route's size. That fits the part outside g
    carrying most of the rest of the g route (inferred; one more inner product per row, of the part
    outside g with the exact g route, would measure it). Put together: the model's cross-factor
    effect is the exact filter's two routes, the g mixing that `factored` also does (all of it, but
    only a quarter to a half along the linear g direction after block 1) and the revision route
    (0.6-1.0, outside g), plus a part along neither: size × (1 − cosine²) = 0.33-0.40 of the exact
    effect in 0.5, 1M+2B, escape/2B and beta b2.5, 0.04-0.27 in the other 2B runs, 1.6 at eps 0.02.
    That last part is the cross-factor share of the fitting error.
  - *Measured, with g clamped wider.* The rerun clamps g after every block at once, in sequence
    (`all`), and g, logit g and g(1 − g) together after block 1 (`1+nl`) and after every block
    (`all+nl`), and measures all four cross terms (they add up to the projection on the exact
    effect: `check` = 0 in every run). Last checkpoint, fractions of each exact route:

    | run | exact g route carried anywhere | … by g after block 1 / every block / every block, 3 forms | … outside g (all+nl clamp) | revision route outside g / inside g (block 1) | along neither |
    |---|---|---|---|---|---|
    | 0.5, 3M+2B | 1.06 | 0.50 / 0.80 / 0.83 | 0.23 | 0.62 / 0.53 | 0.39 |
    | escape/1M+2B | 1.05 | 0.37 / 0.62 / 0.62 | 0.43 | 0.76 / 0.31 | 0.38 |
    | escape/2B | 1.09 | 0.25 / 0.32 / 0.34 | 0.75 | 0.90 / 0.22 | 0.33 |
    | beta_eps0.5 b1.25-b2.5 | 0.96-1.00 | 0.23-0.35 / 0.34-0.44 / 0.36-0.49 | 0.51-0.63 | 0.76-1.73 / 0.13-0.25 | 0.13-0.40 |
    | gap b1.5-b3 | 1.06-1.29 | 0.14-0.23 / 0.24-0.35 / 0.23-0.27 | 0.83-1.03 | 1.12-1.27 / 0.04-0.11 | 0.04-0.27 |

  - *The models carry all of the g mixing that `factored` does* (0.96-1.13 of the exact g route in
    every Bayes-like run), and all of the revision route too (outside g plus inside: 1.15 / 1.07 /
    1.12 in 3M+2B / 1M+2B / 2B). What is left is the part along neither route (0.04-0.40 of the exact
    effect, squared Fisher size).
  - *How much of it goes through g depends on the number of factors: pooling.* With g clamped after
    every block, 3M+2B carries 0.80 of the g route through g, 1M+2B 0.62, the 2B runs 0.24-0.44; with
    the three forms 0.83 / 0.62 / 0.23-0.49. The rest of the g mixing goes by other routes: 0.23 /
    0.43 / 0.51-1.03 of it (with 2 factors most of it, e.g. a direct function of the two parts of
    the token). The share of the whole effect through g (every block) is 0.55 / 0.40 / 0.21.
  - *g in later blocks, not in other forms.* Clamping every block adds 0.1-0.3 to the g route over
    block 1 alone; holding logit g and g(1 − g) as well adds at most 0.05 (in the gap runs it even
    lowers it). So the g route that block 1's clamp missed was mostly g read or recomputed later
    along the later blocks' own g directions, not g carried nonlinearly.
  - *The two kinds of model build the routes in opposite order.* In 3M+2B the g route appears
    through g first (28k: 0.83 of 0.82 carried, nothing outside) and a route outside g grows only
    late (0.23 at 250k), which is why the share through g falls after its peak. In the 2B runs the
    route outside g comes first (escape/2B at 10k: 0.69 of 0.76 outside, 0.07 through g) and the
    route through g grows later (0.34 at 100k).
  - *In 3M+2B the corrected marginals partly ride on g too.* The g part carries 0.53 of the revision
    route there (0.11 at 13k → 0.57 at 118k), against 0.31 in 1M+2B and 0.22 in 2B; with every block
    clamped in all three forms the revision route outside g falls from 0.62 to 0.41. This fits the
    patching: removing g costs 0.54 of the first-order fraction in 3M+2B, 0.20 in 2B.
  - The measured g route outside the block-1 clamp (0.56 / 0.68 / 0.85 for 3M+2B / 1M+2B / 2B) is
    smaller than the earlier inference (0.77 / 0.83 / 0.97): the inferred number also held the g
    part's overlap with the revision route. eps 0.02 is left out of these readings: its effect is
    2.3× too large and the coefficients overshoot (g route through g, every block: 1.75).
  - This fits the patching: removing g costs the first-order fraction although the revision route
    runs outside g, because the corrected marginals need the level of g (r is 90% a function of g),
    while the route by which the other factors' parts of x_t reach them is mostly not g.
  - At eps 0.02 the model's cross-factor effect is still 2.3× too large (cosine 0.55). The
    Mess3-only plateau runs have none of the exact structure (cosine 0.04-0.08, effect 5-7× too
    large).
- **Shortcut test: are the corrected marginals taken from g?**
  ([scripts/paper5_g_shortcut.py](../../scripts/paper5_g_shortcut.py)). Exactly, the belief after
  x_t is the mixture of the two readings of x_(t−1) (genuine, noise), each updated with x_t and
  weighted by s = g' + r. Replacing r by what g predicts of it, r̂ = E[r | g] (binned), gives a
  "proxy" belief; its first-order direction (as fisher_split takes Bayes's) is what a g-shortcut can
  give, and the rest of the true first-order direction is what only the true r gives. The model's
  output is then fitted on both and the pair parts; a model that takes the corrected marginals
  through g takes more of the proxy part than of the residual. Also with r̂ = E[r | g, g_prev].
  - *The exact split, before any model* ([g_shortcut_exact.csv](g_shortcut_exact.csv), sampled
    sequences): g predicts r well in every run but the token-frequency ones (η² 0.73-0.98; unigram
    0.32-0.35), so the proxy already holds nearly all of the corrected marginals. As Bayes takes
    them (½|β u|², fraction of the gap):

    | run | η²(r \| g) | proxy part | residual part | corr. | with g_prev too: η², residual |
    |---|---|---|---|---|---|
    | 0.5, 3M+2B | 0.90 | 0.237 | 0.010 | +0.01 | 0.91, 0.010 |
    | 0.02, 3M+2B | 0.73 | 0.555 | 0.079 | −0.02 | 0.87, 0.042 |
    | escape/1M+2B | 0.95 | 0.246 | 0.005 | +0.04 | 0.95, 0.005 |
    | escape/2B | 0.98 | 0.241 | 0.002 | +0.10 | 0.98, 0.002 |
    | beta_eps0.5 b1.25-b2.5 | 0.88-0.97 | 0.13-0.21 | 0.003-0.026 | −0.27 to +0.21 | 0.92-0.98, 0.002-0.016 |
    | gap b1.5-b3 (eps 0.2) | 0.83-0.95 | 0.21-0.49 | 0.017-0.085 | +0.02 to +0.15 | 0.89-0.98, 0.008-0.043 |

    So a pure g-shortcut would lose only 1% of the gap in 3M+2B at eps 0.5 and 0.2% in escape/2B,
    but 8% at eps 0.02 and in gap/b1.5 (where g_prev halves it). The two parts are nearly
    orthogonal, so the fit can separate them. In the runs where the residual is ~0.2-0.5% of the gap
    its fraction will be noisy.
  - *In the model: no shortcut in 3M+2B.* Fractions of each part taken, mean of the 2 members
    ([g_shortcut_runs.csv](g_shortcut_runs.csv), per run `g_shortcut.png`, all runs
    [grids/g_shortcut.png](grids/g_shortcut.png)):

    | run | step | first order | proxy E[r\|g] / residual | proxy E[r\|g,g'] / residual |
    |---|---|---|---|---|
    | 0.5, 3M+2B | 28k | 0.19 | 0.18 / 0.44 | 0.18 / 0.30 |
    | | 118k | 0.55 | 0.54 / 0.77 ± 0.24 | 0.54 / 0.74 |
    | | 250k | 0.69 | 0.68 / 0.76 ± 0.07 | 0.68 / 0.79 |
    | 0.02, 3M+2B | 40k | 0.21 | 0.24 / 0.01 | 0.19 / 0.39 |
    | | 400k | 0.67 | 0.67 / 0.71 | 0.67 / 0.72 |
    | escape/1M+2B | 100k | 0.60 | 0.60 / 0.84 | 0.60 / 0.70 |
    | escape/2B | 47k | 0.46 | 0.48 / −0.24 | 0.46 / 0.62 |
    | | 100k | 0.60 | 0.61 / 0.18 | 0.60 / 0.70 |
    | gap/b2_eps0.2 | 5.6k | 0.50 | 0.55 / 0.21 | 0.47 / 0.80 |
    | | 50k | 0.83 | 0.83 / 0.81 | 0.82 / 0.93 |
    | beta_eps0.5/b1.25 | 2k | 0.71 | 0.75 / 0.26 | 0.77 / −0.29 |
    | | 20k | 0.87 | 0.89 / 0.71 | 0.89 / 0.58 |

    - *The prediction fails for 3M+2B.* From its escape on, 3M+2B takes the part only the true r
      gives at least as fully as the part g gives (0.44 vs 0.18 at 28k, 0.76 vs 0.68 at the end; also
      1M+2B, 0.84 vs 0.60). Its corrected marginals are not E[r | g] put in place of r. So the
      mediation result (0.53 of the revision route rides on g) and the patching (removing g costs
      0.54 of the first-order fraction) mean that g is an *input* of the model's revision
      (r = g'(1 − g')·(lA − lN)/p needs the level of the noise judgement), not a stand-in for it.
    - *If anything, the two-factor runs are the ones that look like a shortcut, and it is on g and
      g_prev together.* escape/2B (0.18 vs 0.61 at the end), gap/b2 (0.21 vs 0.55 at 5.6k) and 0.02
      in mid training (0.01 vs 0.24 at 40k) lag on the residual beyond E[r | g], but take the
      residual beyond E[r | g, g'] fully (0.62-0.97). Their revision looks like a function of the
      two noise judgements, which fits the earlier finding that the gap runs read g_prev and that g'
      adds most to r at low noise. beta_eps0.5/b1.25 lags on both (0.71 / 0.58 at 20k).
    - Caveats: the residual parts are small (0.2-8% of the gap), so their fractions are noisy (member
      spread up to ±0.24 in 3M+2B mid-training; the 2B residual is 0.2% of the gap). Before the
      projection regime (≲ 10k steps for 3M+2B) the residual fractions run to −10: a tiny part takes a
      large coefficient from the model's unrelated early changes; nothing to read there. The plateau
      and unigram runs are the same.
- **Before the projection regime the fractions are mostly negative** (−0.1 to −0.9), as φ is: early
  on the model is flatter than `factored` along most parts, as `unigram` is.
- **What is left at the end is error orthogonal to the step to Bayes.** 3M+2B at eps 0.5, 250k: KL
  1.13x the gap, orthogonal error 1.07x; the error along the step, (1 − φ)² × gap, is ~0.05x. 1M+2B
  at 100k: 1.10x and 1.04x. The remaining excess loss is fitting error unrelated to the entangled
  correction.
- The Mess3-only runs (20k steps) and the short token-frequency runs (`unigram/`, 3k steps) never get
  the orthogonal error below 5x the gap (3M 24x, 5M 11x, unigram 14x and 34x): nothing to read there.

All runs: [grids/fisher_split.png](grids/fisher_split.png).

#### Adjusted for how much of the factored signal the model has

The fractions above go wrong when the model has not learned all of the factored signal. A model that is
a faint copy of Bayes, log m = t log b + const, is at δ = tΔ − (1 − t) log f. The missing signal
(1 − t) log f is much longer than Δ (½‖log f‖² is 0.15 nats at eps 0.02, the gap ~1e-4), so a small
overlap with Δ is enough to move the fractions. `AdjustedFit` in [bsg/exact.py](../../bsg/exact.py)
therefore fits δ to more directions (all centred under f):

    δ ≈ Σ_i c_i Δ_i + a log f + Σ_S a_S log f_S

f_S is the factored prediction that knows only the factors in S, with the others at their prior; S runs
over all single factors and pairs of factors (15 with five factors, 3 + 3 with three, 2 with two).
From this fit:

- The model's factored signal is M = (1 + a) log f + Σ_S a_S log f_S (δ starts at log f, hence 1 + a),
  and **s = ⟨M, log f⟩ / ‖log f‖²**: 0 = predicts uniform, 1 = has all of it, t for the faint copy.
- `adj:<part>` = c_i / (β_i s), not defined (nan) where s < 0.05.
- `adj:all pairs`: all pair parts as one direction, 0 = product of the exact marginals, 1 = Bayes.
  φ instead starts at `factored`, so it also counts the first-order part.

Check on models with known answers ([fisher_adjusted_selftest.csv](fisher_adjusted_selftest.csv), exact
filter of the 3M+2B runs, 2750 contexts; "uneven": each factor's belief mixed with its prior, keeping
0.95 / 0.9 / 0.6 / 0.8 / 0.5 of it). All pairs should read 0 without and 1 with the joint correction:

| model | s, eps 0.02 / 0.5 | φ | adj: all pairs | adj: first order |
|---|---|---|---|---|
| `factored`, t = 0.1 | 0.10 / 0.10 | −0.65 / −0.35 | 0.00 / 0.00 | 0.00 / 0.00 |
| `factored`, uneven | 0.66 / 0.70 | −0.26 / −0.20 | −0.01 / 0.00 | −0.01 / 0.00 |
| product of exact marginals | 1 / 1 | 0.77 / 0.27 | 0.00 / 0.00 | 1.00 / 1.00 |
| product of exact marginals, t = 0.5 | 0.50 / 0.50 | 0.02 / −0.06 | 0.00 / 0.00 | 1.00 / 1.00 |
| product of exact marginals, uneven | 0.66 / 0.70 | 0.22 / −0.02 | −0.01 / −0.01 | 0.94 / 0.98 |
| Bayes, t = 0.5 | 0.50 / 0.50 | 0.14 / 0.31 | 1.00 / 1.00 | 1.00 / 1.00 |
| Bayes, t = 0.1 | 0.10 / 0.10 | −0.55 / −0.25 | 1.00 / 1.00 | 1.00 / 1.00 |
| Bayes, uneven | 0.66 / 0.70 | 0.30 / 0.33 | 0.54 / 0.70 | 0.94 / 0.99 |

- The last row is below 1 for a reason: mixing a belief with its prior also removes correlations
  (a_i a_j of a pair's is left), so that model does have less of the joint correction than of the signal.
- **Cost: more noise.** Part of each pair direction looks like a partly learned factored signal, and the
  fit cannot use that part. The share that remains is 0.70 (eps 0.02) and 0.28 (eps 0.5) for all pairs
  together, and 0.17 for Bloch-Bloch at eps 0.5, so noise in the output moves that fraction 2.4x more
  than it would without the overlap. The first-order part keeps 0.998. Each run's shares are `own share`
  in its json.
- s is one number for all factors. If the factors a pair joins are learned better than the rest, its
  adjusted fraction is too high, and the other way round.

The runs have not been recomputed yet: this needs their weight checkpoints
(`python scripts/paper5_fisher_split.py` on the GPU machine, which redoes every run whose CSV lacks `s`).
All fractions quoted elsewhere in this file are the plain ones.

### Conclusions

- The step from `factored` to Bayes has two kinds of parts: the exact instead of the factored
  filter's marginals (11-63% of the gap in Fisher terms) and pairwise interactions (≥ 99% of the
  rest); higher orders are negligible here.
- Probes: the first-order terms (mostly what the factored solution already has) are learned first,
  pairwise terms afterwards, Bloch-Bloch before Mess3-Bloch before Mess3-Mess3, and at eps 0.02 only
  the pair type that matters. On the output, weighted by the loss (section 6): the same pair order,
  Bloch-Bloch first also with one Mess3, and the corrected marginals late at eps 0.5 and 0.2.
- Linear readouts of these terms usually beat the model itself, and their remaining error is
  dominated by the first-order terms. Comparisons of R² across terms track their size in log space,
  not their weight in the loss; a loss-weighted per-term measure (true coordinates except one term,
  probed) would separate the two. [scripts/paper5_fisher_split.py](../../scripts/paper5_fisher_split.py)
  measures it on the model's own output instead: the step from `factored` to Bayes is split into a
  first-order part (exact marginals instead of the factored filter's) and one part per pair type, and
  the model's step is fitted to these parts in the Fisher metric at `factored`. Each part's fraction
  is 0 = not taken, 1 = taken as far as Bayes takes it. Results in section 6.

## Factor count with Bloch Walks only: the escape tracks one pair's gap more than the total

[paper5_bloch_count](../../configs/sweeps/paper5_bloch_count.yaml): 2, 3, 4 and 5 Bloch Walks
(beta 3) at eps 0.5, same model, results in [bloch_count/](bloch_count). Only the number of
factors changes. Questions: does the move towards Bayes come later with more factors, does the
order in which the parts are taken change, and does the share of the cross-factor effect routed
through g grow with the number of factors (pooling, section 6)? 2B, 3B and 4B have run (100k, 150k,
200k steps, 2 seeds, full budgets, no early stop; 4.6 h, 7.1 h, 9.4 h compiled); 5B (250k) is running,
started before `fisher_pairs` was added: its per-pair fractions come from its weight checkpoints
(`python scripts/paper5_fisher_split.py runs/paper5_bloch_count`).

What was computed afterwards from 19 weight checkpoints is measured here at every evaluation
(~180 per run; `eval.extras`, [bsg/extras.py](../../bsg/extras.py)): the fisher_split fractions,
the g-shortcut split, and probes of g, g_prev, r, shift, corr1, ls1, ls2 and marg1 at every
stage (including the embeddings), after the final norm and concatenated. Weights are saved 10x
per decade for g_patch and g_mediation. The grids `parts`, `shortcut`, `noise_probes`,
`order1_layers` and `loglinear` in [grids/](grids) are drawn from these columns and so far contain
only these runs.

![fraction towards Bayes and other error, factor count](bloch_count/toward_bayes.png)

| | 2B | 3B | 4B |
|---|---|---|---|
| tokens / pairs | 16 / 1 | 64 / 3 | 256 / 6 |
| gap (nats/token) | 4.6e-5 | 1.7e-4 | 3.5e-4 |
| gap / pairs | 4.6e-5 | 5.6e-5 | 5.8e-5 |
| one Bloch-Bloch pair's part of the gap (fisher_pairs) | 0.75 | 0.24 | 0.11 |
| first-order coordinates (ls1) read after the final norm, R² > 0.75 | 130 | 490 | 1.7k |
| Bloch-Bloch part passes 0 | 150 | 1.0k | 7.2k |
| g read from the residual stream, R² > 0.5 | 1.7k | 6.1k | 12k |
| first-order part passes 0 | ~8k | 11k | 30k |
| halfway (φ ≥ 0.5, two seeds) | 6.7k, 7.1k | 17k, 18k | 36k, 45k |
| other error / gap at halfway | 5.5 | 2.3 | 1.3 |
| other error / (gap / pairs) at halfway | 5.5 | 6.9 | 7.9 |
| other error / one pair's part at halfway | 7.3 | 9.8 | 11.5 |
| φ at the end | 0.82 | 0.80 | 0.74 |
| KL(Bayes ‖ model) / gap at the end | 0.93 | 0.62 | 0.62 |

Steps; the table uses the seed mean unless two values are given. "Parts" are the fisher_split
fractions (section 6): how far the output has moved along the Bloch-Bloch pairwise direction and
along the first-order (corrected marginal) direction, 0 = factored, 1 = Bayes.

- **2B reproduces escape/2B.** Same setup, now compiled and with extras: φ 0.84/0.80 at 100k vs
  0.85/0.84, halfway at the same step. The live measurements do not change training.
- **More factors, later escape, at a smaller multiple of the total gap.** Halfway moves from ~7k to
  ~17k to ~40k steps, and the orthogonal error at that point falls from 5.5x to 2.3x to 1.3x the
  gap. In absolute terms it hardly moves (2.5e-4, 3.9e-4, 4.6e-4) while the gap grows 7.6x. The gap
  grows with the number of pairs (1, 3, 6), but not only through them: ~25% of it is the first-order
  part (the corrected marginals), and the pairwise part per pair shrinks a little with more factors.
  "One pair's part" is that pair's own share of the gap in the split by single pair (½‖βΔ‖²,
  `half_sq_norm` in [fisher_pairs.json](bloch_count/3B/fisher_pairs.json)), the measure section 4
  uses for the mixed runs. Against it the halfway error is 7.3x, 9.8x, 11.5x: it still rises with the number of pairs, but by 1.6x where the multiple of the
  total gap falls 4x. So the escape starts at a few times what one pair contributes, a bit earlier
  for each pair when there are more of them, not when the error reaches a few times the sum.

  The same measure for every earlier run with a reliable halfway point (orthogonal error < 5x the
  gap there; halfway from the seed-mean fraction, so 1M+2B and 3M+2B differ slightly from the beta
  sweep table):

  | run | eps | pairs | other / gap | other / (gap / pairs) | other / one Bloch-Bloch pair's part |
  |---|---|---|---|---|---|
  | 2B (escape/2B, bloch_count/2B) | 0.5 | 1 | 5.4, 5.5 | 5.4, 5.5 | 7.2, 7.3 |
  | 2B beta 2.5, 2, 1.5, 1.25 | 0.5 | 1 | 6.0, 5.2, 3.6, 3.8 | same | 7.7, 6.3, 4.1, 4.2 |
  | 3B | 0.5 | 3 | 2.3 | 6.9 | 9.8 |
  | 4B | 0.5 | 6 | 1.3 | 7.9 | 11.5 |
  | 1M+2B | 0.5 | 3 | 4.2 | 12.6 | 8.7 |
  | 3M+2B | 0.5 | 10 | 2.1 | 21 | 9.3 |
  | 2B beta 3, 2 | 0.2 | 1 | 2.9, 3.1 | same | 6.0, 5.2 |

  The pair's part for the 2B runs is the Bloch-Bloch size in their fisher_split.json (one pair, so
  type and pair coincide; 0.75 of the gap at beta 3, rising to 0.90 at beta 1.25, 0.48-0.60 at eps
  0.2); for 3B and 4B it is measured pair by pair (`paper5_fisher_split.py --sizes-only`, 20k
  rows). The pairs are equal and do not overlap: each Bloch-Bloch pair is 0.237 of the gap in 3B
  and 0.115 in 4B (spread under 0.5%), their directions correlate at most 0.001 with each other
  (0.015-0.02 with the first-order part), and the size of their sum equals the sum of their sizes
  to 0.2% (3B 0.711 vs 0.710, 4B 0.690 vs 0.688). Bayes's own coefficient on each pair is 0.99
  (3B) and 0.98 (4B), with 0.1-0.3% of the gap left to higher orders. So a pair type's share of the
  gap can be divided by its number of pairs, as section 4 does.

  Splitting the gap evenly over the pairs does not work for the mixed runs (12.6x, 21x), because the
  Mess3 pairs carry little of it (section 4). Against the Bloch-Bloch pair's own part the eps 0.5
  runs pass halfway at 6.3-12x (4.1-4.2x for beta 1.5 and 1.25, which cross within the first ~100-300
  steps, where checkpoints are sparse), where the multiple of the total gap spans 1.3-6x. The
  mixed runs (8.7x, 9.3x) fall between 2B and 3B, as if the Mess3 pairs counted for little. The
  eps 0.2 runs move closer too: 5.2-6.0x against 2.9-3.1x of the total gap, because at eps 0.2 the
  first-order part is a larger share of the gap (40-50%). So much of the eps dependence of the
  multiple was also the first-order part. Not reliable, so left out: 3M+2B at eps 0.02 (8.5x the gap
  at halfway; 27x one Bloch-Bloch pair's part), 2B beta 1.5 at eps 0.2 (8.9x, halfway at ~110 steps)
  and 3M (167x); 5M has no halfway point.
- **Same order in all three: pairwise first, corrected marginals last.** The Bloch-Bloch part leaves
  the unigram level (-0.4) first and is at 0.81-0.90 at the end. The first-order part stays behind
  `factored` (negative) until well after the pairwise part has started, and ends at 0.57-0.61 in
  every run. Each stage moves later with more factors, by ~3x per added factor for the pairwise
  part.

  ![parts of the step to Bayes, factor count](grids/parts.png)

- **The corrected marginals start when g appears.** In 3B and 4B the first-order part turns upward
  at the step where the probes of g and r jump from ~0.2 to ~0.85 (6-8k in 3B, ~12k in 4B). In 2B g is readable earlier (1-3k) and the first-order part follows at ~5k.
  g_prev comes later still (R² > 0.5 at 24k, 19k, 48k), as does corr1. At the end g and r are read
  at R² 0.96 in every run. That fits section 6: the marginal correction depends on g.

  ![noise and log-linear targets over training](grids/noise_probes.png)

- **First-order coordinates after the embedding.** The embeddings alone give ls1 at R² 0.84, 0.82,
  0.81: the part of the first-order coordinates that depends only on the last token. In 2B and 3B
  (16 and 64 tokens, d_model 120) a random embedding already holds it at step 0. In 4B
  (256 tokens) it does not (0.37), and the embedding learns it at ~1-2k steps, at the same time as
  the blocks pick up the factored structure. The rest (to 0.99) appears in the blocks; in 3B and 4B
  in a second jump at the escape, mostly after block 1 (which ends at 0.96 and 0.88).

  ![first-order coordinates by stage](grids/order1_layers.png)

- **g-shortcut: the residual beyond E[r|g] is taken in 3B and 4B, not in 2B.** Over the last six
  evaluations the output takes 0.67 (3B) and 0.68 (4B) of the residual beyond E[r|g], against 0.56
  and 0.55 of the proxy part, as 3M+2B and 1M+2B did in section 6. 2B takes 0.31 (seeds 0.13,
  0.48) against 0.58, the lag seen in escape/2B. The part beyond E[r|g, g'] is taken at 0.6-0.8 in
  all three. These directions are only 0.2-0.3% of the gap, so the curves are noisy, and
  meaningless while the model is still behind `factored` (the jumps near 1 before the escape).

  ![g-shortcut split over training](grids/shortcut.png)

- **The joint belief probe loses most; the pairwise coordinates do not.** Concatenated over the
  stages the factor beliefs are read at R² 0.99 in all runs and ls2 at 0.96, 0.95, 0.92, but the
  joint belief (9, 27, 81 dimensions) at 0.99, 0.96, 0.80. The model represents the pairwise
  log-linear terms, which is what the prediction needs, not the full product belief.
- None of the runs has converged. φ is still rising at the end. KL(Bayes ‖ model) is 0.62x the gap
  in 3B and 4B and still falling; in 2B it fluctuates around 1x over the last evaluations.

```
python -m bsg.sweep configs/sweeps/paper5_bloch_count.yaml --keep-going --only 2B 3B 4B
python -m bsg.sweep configs/sweeps/paper5_bloch_count.yaml --keep-going --only 5B
python -m bsg.grid all docs/5-factor
python scripts/paper5_toward_bayes.py --plot docs/5-factor/bloch_count/toward_bayes.png --halfway docs/5-factor/bloch_count/2B docs/5-factor/bloch_count/3B docs/5-factor/bloch_count/4B
```

## Factor count with Mess3 only (sweep set up, not run yet)

[paper5_mess3_count](../../configs/sweeps/paper5_mess3_count.yaml): 2, 3, 4 and 5 Mess3 factors (x
0.15, alpha 0.6) at eps 0.5, otherwise the same as the Bloch-count sweep (250k steps, 500k for 5M;
all extras including `fisher_pairs`, weights 10x per decade), results in [mess3_count/](mess3_count). It tests
the per-pair reading of the escape with a factor whose pairs matter far less for the loss.

| | 2M | 3M | 4M | 5M |
|---|---|---|---|---|
| tokens / pairs | 9 / 1 | 27 / 3 | 81 / 6 | 243 / 10 |
| gap (nats/token) | 1.4e-6 | 5.2e-6 | 1.1e-5 | 1.9e-5 |
| one Mess3-Mess3 pair's part | 1.2e-6 | 1.5e-6 | 1.6e-6 | 1.6e-6 |

Exact values from bsg.exact on 24k rows (3M and 5M agree with plateau/3M and plateau/5M). A
Mess3-Mess3 pair carries ~30x less than a Bloch-Bloch pair (4.6e-5), and the first-order part is
only ~13% of the gap (Bloch: ~25%). At eps 0.3, where the Mess3 gap peaks, a pair is only 1.3x
larger (2.0e-6), so eps stays at 0.5 for comparison with the Bloch runs.

**Prediction.** If the escape starts at 7-12x one pair's part, as in every reliable run so far, it
needs an orthogonal error of ~1-2e-5 (8x one pair: 9.8e-6 for 2M, 1.2e-5 for 3M, 1.3e-5 for 5M).
Power laws fitted to the 20k-step runs (seed mean, from 2k, 5k or 10k steps on) give:

| run | error at 20k | slope | error at 250k | reaches 8x one pair |
|---|---|---|---|---|
| plateau/3M | 1.3-1.5e-4 | -0.5 to -0.7 | 2.5-4e-5 | ~0.7-2.6M steps |
| plateau/5M | 2.0e-4 | -1.0 | 1.2-2e-5 | ~250-400k steps |

With the 5M fits, 12x one pair (1.9e-5) comes at ~170-260k steps and 500k ends at 4-7x one pair,
below the 7.3-11.5x at which 2B, 3B and 4B passed halfway, so 5M gets 500k steps (~1M would be
needed if its slope flattens to 3M's). 2M (no run yet; if it falls like 3M from ~1e-4, ~0.6-2M
steps) and 3M are not expected to start escaping within their 250k. 5M starts further behind and its slope may still flatten, but
on these fits the order could be the reverse of the Bloch runs (7k, 17k, 40k): more factors, earlier.
A clear escape of 2M or 3M well before 250k would speak against the per-pair reading.

```
python -m bsg.sweep configs/sweeps/paper5_mess3_count.yaml --keep-going
python -m bsg.grid all docs/5-factor
```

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
python scripts/paper5_loglinear.py --redraw docs/5-factor/loglinear.png   # same figure from loglinear.npz (seconds)
python scripts/paper5_loglinear.py --runs docs/5-factor/gap/b1.5_eps0.2 docs/5-factor/gap/b2_eps0.2 docs/5-factor/gap/b3_eps0.2 --plot docs/5-factor/gap/loglinear.png   # 2 Bloch Walks, seconds
python scripts/paper5_loglinear.py --runs docs/5-factor/beta_eps0.5/b1.25 docs/5-factor/beta_eps0.5/b1.5 docs/5-factor/beta_eps0.5/b2 docs/5-factor/beta_eps0.5/b2.5 docs/5-factor/escape/2B --plot docs/5-factor/beta_eps0.5/loglinear.png
python scripts/paper5_loglinear.py --runs docs/5-factor/bloch_count/3B docs/5-factor/bloch_count/4B docs/5-factor/bloch_count/5B --n-seq 3000 --plot docs/5-factor/bloch_count/loglinear.png   # 3-5 Bloch Walks, numpy only
python scripts/paper5_loglinear_checks.py      # pair-type sizes vs loss weight (1M+2B), log size per pair type (3M+2B, 1M+2B), factored ceiling (2B); ~1 min
python scripts/paper5_memory_depth.py          # how many recent tokens each part of the step to Bayes needs (minutes)
python scripts/paper5_noise_surprise.py --exact docs/5-factor/0.5   # do g and r carry the parts row by row (seconds; also escape/1M+2B, 0.02)
```

Log-linear probes of the saved checkpoints (GPU machine, needs `runs/` with weights): processes every
run exported here, writes `loglinear_probes.csv`, `loglinear_refs.json` and `loglinear_probes.png` to
the run folder and copies them into the matching folder here (matched by the run name in
`config.yaml`). Restartable; `--export-only` copies finished results again.

```
python scripts/paper5_loglinear_probes.py
python scripts/paper5_order1_tokens.py         # CPU, no checkpoints; order 1 and 2 from the last token vs the untrained model -> order1_tokens.csv/.png, order2_tokens.png, order1_tokens_training.png
python scripts/paper5_order1_tokens.py --stages   # GPU machine; order 1 per residual stage (after the embedding, after each block) and checkpoint -> order1_stages.csv per run, drawn in order1_tokens_training.png
python scripts/paper5_last_token_plateau.py    # plateaus of KL(bayes || model) by slope, against the last_token loss -> last_token_plateaus.csv
python scripts/add_two_token_ref.py docs/5-factor/escape/1M+2B   # CPU, seconds; KL(bayes || two-token predictor) -> two_token.json
python scripts/paper5_fisher_split.py          # same runs; per-pair-type and per-pair fractions towards Bayes of the output
python scripts/paper5_fisher_split.py --selftest     # CPU, no torch; the adjusted fractions on models with known answers -> fisher_adjusted_selftest.csv
python scripts/paper5_fisher_split.py --sizes-only   # only the exact sizes (fisher_split.json, fisher_pairs.json), no checkpoints
python scripts/paper5_noise_surprise.py        # same runs; probes for g (last token genuine?) and r (revision of the one before)
python scripts/paper5_noise_surprise.py docs/5-factor --plot-only --no-export   # redraw noise_surprise(_kl).png from the docs folders
python scripts/paper5_kl_crossings.py          # probe R² at the steps where the model passes last_token, factored, leaves unigram -> kl_crossings.csv
python scripts/paper5_g_patch.py runs/paper5_noise/eps0.5   # GPU; patch the exact g into earlier checkpoints (all exported runs without a path)
python scripts/paper5_g_patch.py docs/5-factor --plot-only --no-export   # redraw the per-run figures from the CSVs
python scripts/paper5_g_patch.py --add --edits random_mean  # GPU; the random control sized as the removal, merged into g_patch.csv
python scripts/paper5_g_patch.py --table                     # cross-run table g_patch_runs.csv
python scripts/paper5_g_exact.py                             # CPU; exact-filter checks of both hypotheses -> g_exact.csv, g_exact.png
python scripts/paper5_g_mediation.py                         # GPU; mediation of x_t,j -> factor i by g, per run (all exported runs without a path; --force recomputes)
python scripts/paper5_g_mediation.py --table                 # cross-run table g_mediation_runs.csv
python scripts/paper5_g_shortcut.py --exact                  # CPU; corrected marginals split into what E[r | g] gives and the rest -> g_shortcut_exact.csv
python scripts/paper5_g_shortcut.py                          # GPU; fit the model on both parts per checkpoint (all exported runs without a path)
python scripts/paper5_g_shortcut.py --table                  # cross-run table g_shortcut_runs.csv
python -m bsg.grid g_shortcut docs/5-factor
python -m bsg.grid g_mediation docs/5-factor
python -m bsg.grid g_patch_all docs/5-factor && python -m bsg.grid g_patch_here docs/5-factor
python scripts/paper5_gprev_layers.py          # same runs; per layer: g_prev at t vs the same number (g) at t-1, g_prev and r beyond g
python scripts/paper5_gprev_route.py           # GPU; same runs; block 2 opened: g_prev after its attention vs its MLP, g at t-1 removed/swapped, attention t -> t-1 cut
python -m bsg.grid gprev_route docs/5-factor
```

Both also take run folders, e.g. the token-frequency runs (`configs/sweeps/paper5_unigram.yaml`,
skewed replacement tokens; exported to `unigram/`): `python scripts/paper5_fisher_split.py runs/paper5_unigram`.
