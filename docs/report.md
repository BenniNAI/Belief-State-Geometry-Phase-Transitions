# How transformers leave the factored solution: what we have learned so far

## Question and setup

Shai et al. (2026) show that transformers trained on a product of independent hidden processes
represent the factors separately ("factored"), even when a noisy channel couples them and the
factored representation therefore costs loss. Later in training the models recover part of that
loss. We asked **when and how** the model leaves the factored solution. Two theories make different
predictions for the escape time: mode-by-mode learning (t* ∝ ΔL^-0.5) and a free-energy balance (t*
∝ ΔL^-1), where ΔL is the loss gap of the factored predictor.

We train small transformers (4 layers, width 120, as in the paper's code) on the paper's 5-factor
process: three Mess3 and two Bloch Walks, 432 joint tokens, with probability ε replaced by a random
token. We also train reduced versions (2 Bloch Walks, 1 Mess3 + 2 Bloch, 3 or 5 Mess3) and sweep ε
and the Bloch Walk parameter β. We compare the model with the
exact reference predictors (`bayes` a.k.a. joint, `factored`, `projected`, `unigram`) and probe its residual stream for any function of the belief. These labels differ from the paper in that our `factored` is calculated by projecting the joint belief onto the factored subspace (and thus depends on the noise ε) after each token, and then updating using the joint transformation matrices. In contrast, `projected` is the projection of the full joint belief states, but the belief updates are still based on the joint rather than the projected states.
Deviations from the paper: batch 5000 instead of 25000, constant learning rate.

## Main findings

1. **There is no factored loss plateau.** The model learns the factored structure early, but its
   fitting error then falls only slowly (≈ t^-0.6) and stays above the factored gap for a long time.
   The gap itself is small and not monotone in ε (∝ ε² only for small ε, peaking near ε ≈ 0.3): for
   three Mess3 factors with the paper's parameters, getting the fitting error below it would take
   10^7-10^9 steps. Even in the large-ε windows chosen to be resolvable, no run settled at
   `factored` before leaving it. The escape always starts while the model is still converging.

<p align="center"><img src="5-factor/0.5/curves.png" width="720"></p>

<p align="center"><em>Figure 1. Three Mess3 + two Bloch Walks, ε = 0.5. Top left: the excess loss never stays at the factored line (blue dashed). Top middle: from ~40-50k steps the model is closer to Bayes (black) than to the factored predictor (blue). Bottom middle: the residual stream collapses to ~5 dimensions at ~1.5k steps, then slowly grows to ~40.</em></p>

2. **The escape starts when the remaining error is a multiple of the gap, and that multiple depends
   on the setting.** Near the factored predictor f, KL is half a squared distance in the Fisher
   metric, which in log-probability coordinates reads ‖u‖² = Σ_x f(x) u(x)², averaged over
   contexts. Let Δ = log b − log f be the step from f to Bayes b, so that gap = KL(b‖f) ≈ ½‖Δ‖²,
   and δ = log m − log f the model's step. The fraction of the way to Bayes is the projection
   φ = ⟨δ, Δ⟩ / ‖Δ‖² (0 = factored, 1 = Bayes), and the rest of the error is the orthogonal part,
   KL(b‖m) − (1 − φ)² gap ≈ ½‖δ − φΔ‖². The three KLs give φ exactly:
   φ = Σ_x (b − f)(x) (log m − log f)(x) / (2 gap), averaged over contexts. Only reading φ as a
   projection needs the KLs to be small. φ passes ½ when the orthogonal error is a few times the gap.
   The multiple depends on ε and on the factors: about 4-6× for two Bloch Walks at ε = 0.5, about 3×
   at ε = 0.2, and smaller with more factors at the same ε and gap (5.4×, 4.4×, and 2× for 2B, 1M+2B,
   and 3M+2B, respectively, at ε = 0.5). Within one setting it drifts only slightly with the gap (log-log slope 0.86,
   where 1 means proportional). The fall with more factors comes largely from counting
   pairs: with 2, 3 and 4 Bloch Walks (1, 3 and 6 pairs) the multiple of the total gap falls from 5.5×
   to 2.3× and 1.3×, and halfway comes at ~7k, ~17k and ~40k steps. Against one Bloch-Bloch pair's own
   part of the gap it is 7.3×, 9.8× and 11.5× (the pairs are equal and do not overlap), and every run at ε = 0.5, mixed ones included, falls in
   6.3-12× (two fast large-gap runs at ~4×). The ε = 0.2 runs move closer as well (5-6× instead of 3×):
   at smaller ε the first-order part is a larger share of the gap. So the escape starts at a few times what one pair contributes, somewhat earlier per pair
   when there are more of them ([factor count](5-factor/README.md#factor-count-with-bloch-walks-only-the-escape-tracks-one-pairs-gap-more-than-the-total)). The 5-factor runs reach about 0.78
   of the way at ε = 0.5 (250k steps) and 0.58 at ε = 0.02 (400k). Their final loss is about the
   factored loss at ε = 0.5 (1.1× the gap) and still 6-7× the gap at ε = 0.02. More factors mean a
   longer early plateau at the unigram level and a slower move towards Bayes; the Bloch Walks set
   the size of the gap and are learned first.


<p align="center"><img src="5-factor/collapse.png" width="720"></p>

<p align="center"><em>Figure 2. Fraction φ of the way from the factored predictor to Bayes, against the orthogonal error (left) and that error relative to each run's gap (right). Relative to the gap, the runs pass ½ at a few times their gap, with a multiple that depends on the setting: ~4-6× for two Bloch Walks at ε = 0.5 (blue), ~3× at ε = 0.2 (orange), 4.4× for 1M+2B (grey) and ~2× for 3M+2B (black).</em></p>

3. **The factored geometry is real but uneven.** At ε = 0.02 each Mess3 factor sits in exactly 2 dimensions, as predicted (3 in the
   Mess3-only runs at ε = 0.5). The Bloch Walks keep their belief in a plane that a linear probe
   reads well (R² = 0.87-0.99 from its two directions), but much of their variance lies outside it.
   In the two-Bloch runs the exact factored belief needs exactly 4 directions of the final layer,
   whereas the model's best 4 hold only 58-78% of its variance (72% without noise). Varying one Bloch
   Walk moves the activations in 8-22 directions (n95 = 8-22), already ~10 without noise and more
   with it (20 at ε = 0.2). No linear function of the belief, factored or joint, spans that many (2
   and 6). So this extra variance is either a nonlinear function of the Bloch Walk state or depends
   on the input history beyond it; we have not yet told the two apart. Using the paper code's coordinates for the Bloch Walk
   states, we reproduce its factored/joint reference dimensions (10 / 136 vs
   10 / 135 at ε = 0.02); runs with fewer factors have factored references of 4-6 (2 per factor), so
   "10" is the five-factor number. At the collapse the Bloch Walks get their subspaces first.

<p align="center"><img src="5-factor/0.5/pca_geometry.gif" width="720"></p>

<p align="center"><em>Animation 1. Geometry over training (log time), three Mess3 + two Bloch Walks at ε = 0.5. (a) Exact factor beliefs, a linear probe from the whole residual stream, and a probe from only the 2 leading directions along which the activations move when only that factor's input varies. (b)-(c) Explained variance and dimension over training against the factored and joint references. (d) Dimension per factor, pooled over the other factors vs within one configuration. (f) KL to each reference predictor; low = the model behaves like it. Over training: nothing learned for the first ~1k steps, then the collapse to 3-5 dimensions with the Bloch Walks formed first (~3k steps) and the Mess3 factors by ~6k, then the slow growth of the dimension. The vary-one column and (d) update only at weight checkpoints (3 per decade).</em></p>

4. **In log coordinates the escape is the learning of pairwise interactions.** Writing the log of
   the joint belief as a sum of single-factor terms, pairwise terms, and so on (a log-linear model),
   the gap left by the exact factor marginals is ≥ 99% pairwise at every ε we checked; higher orders
   are negligible. The factored predictor's own marginals are also slightly off, which is the rest of
   its gap (11-63%, most at small ε).
   Linear probes show the model learns the first-order terms first (≈ 1.5k-6k steps at ε = 0.5) and
   the pairwise terms slowly afterwards (R² = 0.5 at ~28k, 0.83 at 250k), in a fixed order:
   Bloch-Bloch, then Mess3-Bloch, then Mess3-Mess3. At ε = 0.02 it learns only the Bloch-Bloch pair,
   the one that matters for the loss there. Splitting the step from the factored predictor to Bayes
   into these parts and fitting the model's own output to them in the Fisher metric, which weights
   each part by its effect on the loss, gives the same order (Figure 4). At ε = 0.5, Bloch-Bloch
   passes half at ~13k steps, Mess3-Bloch at ~59k and the corrected marginals at ~118k; Mess3-Mess3
   is at 0.35 by 250k. The corrected marginals are late although they are first order: the factored
   filter's update on each token is already exact, so what it misses is how the correlations left by
   one token (was it noise for all factors?) move the marginals at the next. In the exact filter the
   last token alone gives none of this correction but 85-97% of each pair part. So for the model the
   correction is a further step on top of the pair correlations, which fits it coming after them.
   Probes find whether the last token was noise in the residual stream early, at the same checkpoint
   as the Bloch-Bloch part. Patching the exact value into the residual stream shows that the model reads
   it only from ~13k on, and then mainly for the corrected marginals. Removing it after block 1 undoes
   0.4-0.5 of their fraction (a random edit of the same size undoes 0.1-0.2) but at most 0.12 of the
   pair parts, and the exact value adds up to 0.28 to
   them. So the pair parts do not wait for this number, and the corrected marginals are held back by how
   precisely the model computes it. The same holds in all noisy runs: the exact value never adds more
   than 0.04 to a pair part. The model starts reading it 2-20× after it beats `last_token`, and the
   effect grows until the end of every run. How much of the corrected marginals goes through it is
   larger the more factors there are (0.54 in 3M+2B, 0.32 in 1M+2B, 0.20 with two Bloch Walks).
   With Bloch Walks only, most of what removing it costs is in what the factored filter already does,
   whose update also weighs by this value. Changing one factor's part of the last token while holding
   this value fixed shows how much of that factor's influence on the others the model routes through
   it: 0.17, 0.26 and 0.36 with 2, 3 and 5 factors (0.28, 0.40 and 0.54 of the exact filter's share).
   In the exact filter, pairs of factors suffice to compute the value itself, but not how uncertain
   it is, g(1 − g), once there are 5 factors. So the more factors, the more the model pools this
   evidence into one scalar. The rest of that influence, outside the value, carries the exact filter's
   revision route (the corrected marginals) in proportion to how much of them the model has learned
   (correlation 0.92 over training and runs). Measured against the exact filter's two routes, the
   models carry all of the mixing by the noise judgement that the factored filter also does, and all
   of the corrected marginals, up to an error of a third of the effect's size or less. How much of the
   mixing goes through the value itself, clamped after every block, grows with the number of factors:
   0.80 with five, 0.62 with three, 0.24-0.44 with two, where most of it takes other routes. The
   five-factor model builds the route through the value first and other routes later; the two-factor
   models the other way round. Yet the five-factor model does not use the value as a stand-in for
   the revision: splitting the corrected marginals into what the value alone predicts of the revision
   and the rest, it takes the rest at least as fully (0.76 vs 0.68 at the end). It uses the value as
   one input to the revision, not in place of it. The two-Bloch models lag on that rest but take what
   the previous token's noise judgement adds to the value.
   With one Mess3 factor Bloch-Bloch also comes first, which the probes' R² had reversed. This fits
   the exact gradient analysis of the factored plateau (done for three Mess3 factors), whose leading escape directions are pairwise-interaction modes.

<p align="center"><img src="5-factor/0.5/loglinear_probes.png" width="720"></p>

<p align="center"><em>Figure 3. Linear probes for the log-linear terms, three Mess3 + two Bloch Walks at ε = 0.5. Left: first-order terms (blue) are learned at ~1.5-6k steps, pairwise terms (orange) slowly afterwards; higher orders stay at 0. Middle: Bloch-Bloch pairs first, then Mess3-Bloch, then Mess3-Mess3. Right: KL of the model (black) and of readouts built from the probes.
Note that most of the excess loss still comes from the first order terms.</em></p>

<p align="center"><img src="5-factor/0.5/fisher_split.png" width="720"></p>

<p align="center"><em>Figure 4. The same run, read from the model's output: fraction of each part of the step from the factored predictor to Bayes that the model has taken (Fisher metric; 0 = factored, 1 = Bayes; bold where the remaining error is below 5× the gap). Bloch-Bloch first, then Mess3-Bloch, the corrected marginals and Mess3-Mess3. Right: almost all of the remaining error (red) is orthogonal to the step to Bayes.</em></p>

5. **Late in training the factor subspaces start to depend on each other.** Only in the five-factor
   run at ε = 0.5 do the factor subspaces clearly turn with the other factors: from ~6k steps a
   factor's subspace pooled over configurations of the other factors is 1.5-2× larger than within
   one (1-1.4× in every other run). A joint representation has such interactions and a factored one
   does not; together with the pairwise terms of finding 4, this makes the representation partly
   entangled. The sizes say less. Both grow late, to 15-22 (pooled) and 9-14 (within) dimensions per
   factor at 250k (exact joint belief: ~95 and 11), and the final-layer n95 rises from ~10 to ~40
   while the model moves towards Bayes. But as for the Bloch Walks in finding 3, these counts also
   include variance that is no linear function of the belief, and there is no five-factor control
   without noise. Without noise (two Bloch Walks) the final layer ends with no linearly readable
   product features: its joint-belief R² is 0.59, against 0.56 from the two factor beliefs alone,
   after a peak of 0.73 around 3k steps. Without noise the next-token prediction does not need the
   products, and the model drops them; the extra Bloch Walk directions of finding 3 remain.

<p align="center"><img src="5-factor/grids/pca_cev_grid.gif" width="720"></p>

<p align="center"><em>Animation 2. Cumulative explained variance of the final-layer residual stream at each weight checkpoint, for every run, on one shared log-time clock (shorter runs freeze at their last checkpoint); dashed: factored and joint references (the analogue of the paper's Fig. 12).</em></p>

6. **Linear readouts usually beat the model's own output.** A probe reading the first- and
   second-order log terms from the final residual stream predicts better than the model at ε = 0.5
   (8e-5 vs 1.4e-4 nats/token, below the factored gap of 1.2e-4). This does not mean the model
   wastes information: the probe is supervised and is handed the exact nonlinear decoding step. Most
   of the readout's remaining error comes from small errors in the first-order terms, not from
   missing interactions.

7. **With five factors, training starts with a stage of pure token-frequency guessing.** Early on the
   model's output is close to the `unigram` predictor. In all runs above this could not be read as
   "it has learned the token frequencies", because there all tokens are equally frequent and a model
   that has learned nothing but to output a flat distribution looks the same. We therefore trained
   on a version with unequal frequencies (replaced tokens drawn from a Zipf distribution, frequencies
   up to 7.8× apart). With three Mess3 + two Bloch Walks the model matches the frequencies from step
   ~20-50 (slope 1.00 of its log-probabilities on log frequency) and ignores the context until
   ~1000-1400 steps: at the minimum of KL(unigram‖m), context dependence of any kind makes up 1.4% of
   it. The original ε = 0.5 run ignores the context in the same way (1.3% at ~700 steps). Two Bloch
   Walks alone also learn the frequencies but have no such stage. Their output already depends on the
   context at the minimum (79% of the KL, at ~60 steps), which is only the point where a falling
   initial error meets growing context use. What keeps the five-factor model from matching the
   frequencies exactly is partly that it follows recent batches: their random frequency fluctuations
   explain about half of the remaining error at 100-200 steps. Details are in the
   [5-factor README](5-factor/README.md#is-the-early-unigram-stage-token-frequency-guessing).

<p align="center"><a href="5-factor/grids/unigram_stage.png"><img src="5-factor/grids/unigram_stage.png" width="100%"></a></p>

<p align="center"><em>Figure 5. Frequency guessing in four runs at ε = 0.5 (click to enlarge): the original three Mess3 + two Bloch Walks with equal token frequencies (0.5), and with unequal frequencies two Bloch Walks (2B), three Mess3 + two Bloch Walks (3M+2B), and the latter at a quarter of the learning rate (3M+2B_lowlr). "Distance to unigram": the distance to the token frequencies (blue) is the sum of two parts: how far the model's typical output, averaged over contexts, is from the frequencies (orange), and how much its output changes with the context (green). In the five-factor runs green almost vanishes before it rises; in 2B it is already the larger part at the minimum of blue (vertical line). Yellow: distance to a uniform output; dashed: a model that counts the tokens seen so far. "Are the frequencies learned?": slope on log frequency, 1 = learned (undefined for equal frequencies). "Is the context used?": 0 = no useful context dependence, 1 = Bayes.</em></p>

## The picture so far

With five factors the model first only guesses tokens by their frequency, for ~1k steps. After that
it does not go through clean phases. It factors early, with each Mess3 factor in a
2-dimensional plane and each Bloch Walk in a plane plus extra directions of its own, then keeps refining the
factored solution and, once the remaining error is a few times the factored gap, starts adding
pairwise interaction terms. That shows up as a slow move towards Bayes, a growing pairwise R², a
rising dimension (in the two-Bloch runs partly the Bloch Walks' own embedding growing) and, with
five factors at large ε, factor subspaces that turn with the other factors. The order is set by size
and loss relevance: Bloch Walks before Mess3, Bloch-Bloch pairs before pairs with Mess3.

```mermaid
flowchart LR
  A["Token-frequency guessing,<br/>context ignored<br/>(a clean stage only with five factors)"] --> B["Collapse and factoring<br/>first-order terms<br/>Bloch Walks before Mess3"]
  B --> C["Slow refinement<br/>+ pairwise terms once the error is a few × the gap<br/>Bloch-Bloch → Mess3-Bloch → Mess3-Mess3"]
  C --> D["Five factors, ε = 0.5:<br/>factor subspaces turn,<br/>dimension ~10 → ~40"]
```

<p align="center"><em>Timeline for three Mess3 + two Bloch Walks at ε = 0.5: up to ~1.5k steps,
~1.5-6k, from ~6k on, and growing late (halfway to Bayes at ~45k).</em></p>

## Caveats

- Probe R² compares terms by their size in log coordinates, not by their weight in the loss; for
  example the Mess3-Bloch terms are 5× larger but matter less for prediction. The Fisher split on
  the output (Figure 4) weights them by the loss.
- Batch 5000 and a constant learning rate, 2 seeds per setting; the runs at ε = 0.5 do not quite reach
  the factored loss, whereas an external note on the same process with a different training setup
  reached ~7e-5 nats/token.
- The frequency-guessing test (finding 7) covers two processes (three Mess3 + two Bloch Walks, two
  Bloch Walks) and one choice of unequal frequencies. Five Mess3 also ignore the context at the
  minimum, but with equal frequencies.
- The vary-one geometry uses clean per-factor input sequences, which are atypical at ε = 0.5 and may
  exaggerate the turning of the subspaces; with only two factors the exact joint belief is so small
  (6 dimensions) that turning could hardly show at all.

## Open questions

- What sets the length of the frequency-guessing stage? It is clean only with five factors, and at a
  quarter of the learning rate it ends 2.5-2.8× later, not 4×.
- What are the extra Bloch Walk dimensions: a nonlinear function of the state (log-probabilities, a
  discrete code for clusters of reachable states), or information about the history beyond the
  belief? Regressing the activations on flexible functions of the exact belief would tell.
- Why do the factor subspaces turn at ε = 0.5 with three Mess3 + two Bloch Walks but not with five
  Mess3 at the same ε: the Bloch Walks, the longer training, or both?
- What sets the multiple of the gap at which the escape starts? Against one Bloch-Bloch pair's own
  part of the gap, most of its fall with more factors and at smaller ε goes away (5-12× in every
  reliable run), but per pair it still rises 1.6× from 1 to 6 pairs. Is it what mode-by-mode learning predicts once fitting error is included,
  and does a setting with a real loss plateau exist in which the original scaling test can be run?
