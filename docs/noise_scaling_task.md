# Task: test how the escape time from the factored plateau scales with noise

You are working in this repository (`bsg`). Read `README.md` first. It explains the processes,
reference predictors, order parameters, sweeps and conventions, and most of what this task
needs already exists. Build on the existing code; don't duplicate it.

## Background: the question

Shai et al. (2026), *Transformers learn factored representations* (arXiv 2602.02385, Sec. 4.3,
Fig. 4b, App. D.5), train on a product of independent factors whose emitted token goes through
a noisy channel (`type: product` with `noise: eps` here). Training goes through three phases:

1. The residual stream collapses within a few hundred steps.
2. It settles on the factored representation (about 2 dimensions per 3-state factor), even
   though for eps > 0 that representation is lossy.
3. Much later, it slowly expands to more dimensions to recover the lost information.

The paper gives no quantitative account of *when* the expansion starts. Two approximate
theories make different predictions:

- **Mode-by-mode learning** (deep linear networks; Saxe et al. 2014, 2019). Under gradient
  descent, a mode of the input–output correlation with singular value s is learned on a
  timescale of about 1/s. At the factored plateau, the expected gradient with respect to the
  logits is proportional to delta(c) = p_bayes(.|c) - p_factored(.|c). So the escape modes
  are the eigenvectors of C = E_c[delta delta^T], and s_k = sqrt(eig_k(C)).
  Prediction: **t\* ∝ 1/s_1**.
- **Free-energy balance** (singular learning theory; Watanabe; Chen et al. 2023,
  arXiv 2310.06301). The posterior prefers the lower-complexity factored solution until
  n·ΔL > Δλ·ln n. Here n is the number of samples seen, ΔL the per-sample loss gap and Δλ
  the difference in learning coefficients.
  Prediction: **n\*/ln n\* ≈ Δλ/ΔL**, i.e. t\* ∝ (1/ΔL)·log.

Because KL divergence is quadratic in small perturbations, s_1² ∝ ΔL to leading order. The
cleanest discriminator is therefore the **log–log slope of t\* against ΔL**:

- about **−0.5** for mode learning;
- about **−1**, or slightly steeper because of the log, for free energy.

Using ΔL as the x-axis removes the need to know how ΔL depends on eps. The slope against eps
alone can't tell the theories apart if ΔL isn't ∝ eps². The README's numbers suggest it isn't:
the factored gap goes from ~3e-6 to ~8e-6 nats/token between eps = 0.1 and 0.3, a local
exponent below 1.

For reference, onsets read off the paper's Fig. 4b, defined as n95 rising one dimension above
the plateau of ~11 with Adam, batch 25000, 5 factors (3 Mess3 + 2 Bloch walks, which are not
implemented here):

| eps | ~onset (steps) |
|---|---|
| 0.5 | 4.4k |
| 0.3 | 6k |
| 0.2 | 12k |
| 0.1 | 27k |
| 0.05 | ~200k, barely resolvable |

That gives a slope against eps of about −1.2 for eps between 0.1 and 0.5. These are rough
readings from a low-resolution figure, all at large eps, and with Adam (the 1/s prediction is
derived for plain gradient descent). They motivate the experiment but don't answer it.

## Working rules

- Create a branch `noise-scaling` and commit after each phase with a clear message.
- Don't change existing defaults or behaviour. New options must default to current behaviour.
- Train in float32, as now (see README "Precision"). Do all theory computations in float64.
- Add pytest tests for new code and keep the whole suite passing (`pytest -q`).
- `runs/` is git-ignored. Keep large outputs there. Commit code, configs, small CSVs/plots
  under `docs/noise_scaling/` and the final report.
- **Stop and report to me at the checkpoints marked STOP.** Don't launch anything expected to
  take more than ~2 GPU-hours without my go-ahead. Give runtime estimates before asking.

## Phase 1: exact plateau quantities (no training)

Add `bsg/theory.py` with a CLI (`python -m bsg.theory ...`). For a process spec, context length
and BOS setting, it should estimate by Monte Carlo over sequences:

1. **ΔL_tok**: mean over contexts and input positions of KL(p_bayes ‖ p_factored), with a
   standard error over sequences. It must agree with `reference.json["factored"]["mean"]`
   (`analysis.reference_summary`) on the same eval set. Also report ΔL_seq = ΔL_tok × ctx_len.
2. **Gradient-signal spectrum**: C = E_{c,t}[delta delta^T] (V×V) with
   delta = p_bayes − p_factored. Report:
   - eigenvalues s_k², with s_1 = sqrt(largest);
   - the participation ratio of the spectrum;
   - the number of modes needed for 95% of trace(C).

   delta sums to zero, so the all-ones direction has eigenvalue 0. That's expected.
3. **Fisher-weighted check**: C_chi = E[(delta/√p_bayes)(delta/√p_bayes)^T]. Verify that
   trace(C_chi) ≈ 2·ΔL_tok at small eps.
4. Optionally, all of the above per input position.

Reuse what already exists: `TorchProcess.filter`/`predict`,
`make_projection(..., factored=True)` + `projected_filter` (that is the `factored`
reference), and `align` for the BOS/position convention.

For precision:
- Process in chunks.
- Use enough sequences that the relative standard error of ΔL is below 2% at the smallest
  eps. Report the n used.
- Use the same generator seed for every eps (common random numbers), so curves against eps
  are smooth enough to differentiate.

Tests:
- At eps = 0, ΔL and C are 0 to about 1e-12.
- ΔL matches `reference_summary`.
- trace(C_chi)/(2ΔL) → 1 as eps → 0 (within 5% at the smallest eps tested).

Run it for three Mess3 factors, ctx_len 8, bos true, about 15 log-spaced eps values from 1e-3
to 0.5, with two factor settings:

- **paper**: x = 0.15, alpha = 0.6;
- **sharp**: x = 0.05, alpha = 0.85. The README says this raises the gap by roughly 1000×.

Save `docs/noise_scaling/theory/theory_<setting>.csv` and a plot with four panels against eps:
ΔL_tok, s_1, s_1²/ΔL_tok, and the number of escape modes. Add the local log–log slopes of
ΔL and s_1.

Questions to answer:
- Over which eps range is ΔL ∝ eps² (perturbative)?
- Is s_1² ∝ ΔL?
- Does the number of significant escape modes change with eps? If it does, Δλ probably
  changes too, which flattens the free-energy prediction.

**STOP.** Report the tables and plots, and propose:
- the factor setting (probably *sharp*, because the paper setting's gaps are ~1e-6 and the
  expansion may not happen within any feasible budget);
- an eps grid of 6–8 values in which ΔL spans at least 1.5 decades, preferably within the
  perturbative range.

## Phase 2: pilot and timing

1. Write `configs/noise_scaling.yaml` from `factored_noise.yaml`:
   - the chosen factors;
   - ctx 8 + BOS;
   - the paper's model (4 layers, d_model 120, 3 heads, d_mlp 480);
   - Adam lr 5e-4;
   - `eval.per_decade: 40` for finer time resolution.

   Keep the batch size **fixed across all runs**. Use 25000, as in the paper, if throughput
   allows. Otherwise choose a smaller fixed value and say so in the report.
2. Saved weights: at per_decade 40, saving every checkpoint costs gigabytes per run. Add an
   option, e.g. `eval.save_weights_per_decade: 3`, that saves weights only at a sparse
   log-spaced subset plus the final step. The default stays at current behaviour. Phase 5
   needs weights from the plateau and from after the expansion.
3. Measure throughput with a 200-step run and report seconds per step and peak memory.
4. Pilot: run the largest and the smallest eps of the proposed grid, 2 seeds, long enough to
   see the plateau and, at the largest eps, the expansion. Check that:
   - n95 at the final layer (`layer = "4"`) plateaus near the factored value (≈6 for 3
     factors) and later rises;
   - KL(factored ‖ model) gets small during the plateau.
5. Use the pilot onset at the largest eps to extrapolate the smallest eps's onset under both
   hypotheses (slopes −0.5 and −1 against ΔL). Turn that into a step count and GPU-hours for
   the full sweep.

**STOP.** Report the pilot curves, the extrapolation and the proposed budget. If the −1
hypothesis puts the smallest eps out of budget, propose dropping it or shifting the grid.
Don't silently cap training: a run that ends before onset must be marked as censored.

## Phase 3: main sweeps (after my go-ahead)

- `configs/sweeps/noise_scaling_adam.yaml`: eps grid × lr ∈ {2.5e-4, 5e-4}, `n_seeds: 4`.
  The lr arm separates "time in steps" from "time in lr × steps".
- `configs/sweeps/noise_scaling_sgd.yaml`: at least 4 eps values with plain SGD (momentum 0),
  `n_seeds: 4`. This is the clean test of the 1/s prediction, which is derived for gradient
  descent, not Adam. First do a short lr scan at one eps and pick the largest stable lr that
  reaches the factored plateau in reasonable time. SGD may need many more steps; if it's too
  slow, report that rather than switching to momentum without telling me.

Sweeps can be restarted (finished runs are skipped).

## Phase 4: analysis

Add `bsg/scaling.py` (CLI: `python -m bsg.scaling runs/<sweep> --theory docs/noise_scaling/theory/theory_<setting>.csv`).

For each run and member, compute these times:

- **t_entry**: from `summarize.transitions` (KL(factored ‖ model) < 0.5·gap).
- **t_onset_n95**:
  - plateau level = median n95 at the final layer over checkpoints from t_entry up to the
    first rise;
  - onset = first checkpoint after t_entry where n95 ≥ plateau + 1 for at least 3
    consecutive checkpoints.
- **t_exit at frac 0.9 and 0.5**: excess loss falls below 0.9·gap (10% of the gap recovered)
  and below 0.5·gap (half recovered). Reuse `summarize.transitions` with `frac`.
- **Censoring**: runs that never reach onset are censored. Keep them in the CSV and plots,
  but exclude them from the fits, and report how many there are.

Join with the theory CSV (ΔL_tok, ΔL_seq, s_1, number of modes) and write
`docs/noise_scaling/scaling.csv`.

Fits, with bootstrap 95% CIs over members, separately for each optimizer, lr and time
definition:

- slope of ln t\* against ln ΔL_tok (main discriminator: −0.5 against −1);
- slope of ln t\* against ln s_1 (mode learning predicts −1);
- the log-corrected free-energy form: regress ln(n\*/ln n\*) on ln ΔL_seq, where
  n\* = t\* × batch_size is the number of sequences seen per member (predicts −1);
- slope against eps, for comparison with the paper's figure.

Plots:
1. t\* against ΔL (log–log) with reference lines of slope −0.5 and −1, coloured by
   optimizer/lr, with censored runs marked.
2. The same with lr × steps on the y-axis, to see whether the lr arms collapse.
3. Final n95 against the number of escape modes.

**STOP.** Report the slopes and CIs, and say which hypothesis is favoured under each time
definition and optimizer. Say plainly if the definitions disagree.

## Phase 5 (optional; ask before starting)

1. **Δλ from the local learning coefficient.** Use devinterp's SGLD estimator through
   `bsg.model.SingleModel` (see README "LLC"). Estimate λ at a plateau checkpoint and at a
   post-expansion checkpoint for 2–3 eps values. Then compute the predicted n\* from
   n/ln n = Δλ/ΔL_seq and compare it to the measured n\* in absolute terms, not just the
   slope. Calibrate the SGLD hyperparameters (step size, localization, number of draws) and
   report how sensitive the estimate is to them.
2. **Bayesian transition in n.** At one eps, use `data.dataset_size` in a grid spanning about
   0.1×–10× the predicted n\*, and train to convergence. Does the converged solution switch
   from factored to expanded near n\*? This is the setting SLT actually describes, as opposed
   to online SGD.

## Final deliverable

Write `docs/noise_scaling/report.md` (2–4 pages) covering:

- the setup, including any deviations from this plan and why;
- the theory table;
- the main plot;
- the slope table with CIs;
- the verdict, with caveats: Adam versus SGD, the onset definition, censoring, Δλ varying
  with eps, and that the results are for 3 Mess3 factors rather than the paper's 5.

Also add one line per new command to the README's experiment table.
