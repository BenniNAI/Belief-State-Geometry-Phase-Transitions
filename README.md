# Belief state geometry: phase transitions in learning

Code for training small transformers on hidden-Markov-model data with known belief geometry, and for tracking order parameters of how that geometry is learned: factored vs joint representations (Shai et al. 2026, *Transformers learn factored representations*), source inference in nonergodic mixtures (Ray, Riechers & Shai 2026, *The geometry of nonergodic composition*), and the original Mess3/RRXOR results (Shai et al. 2024).

Everything is in PyTorch. Several seeds are trained in parallel inside one model, so sweeps with many seeds cost little more than single runs.

## Setup (GPU machine)

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# PyTorch with CUDA: get the current command from https://pytorch.org/get-started/locally/
# RTX 50-series (Blackwell, e.g. RTX 5070) needs PyTorch >= 2.7 built for CUDA 12.8 or newer
# (cu128 or later); older builds such as cu126 fail with "no kernel image is available".
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q                            # ~80 tests, ~30 s; run from this folder
```

On Windows, plain `pip install torch` gives a CPU-only build, so use the index URL. Runs use the GPU automatically when one is visible (override with `--set device=cpu` or `device=cuda:1`).

**GPU memory.** Training memory grows with `n_seeds x batch_size x ctx_len`. `train.grad_accum: k` splits each batch into k micro-batches with the same gradient and roughly 1/k of the activation memory. The progress lines and `done.json` report peak GPU memory. Approximate training memory, measured on CPU, so treat as rough:

| Config | As published | Shipped setting |
|---|---|---|
| `mess3_replication`, `rrxor_replication` | < 0.2 GB | same |
| `factored_coupling`, `factored_two_channels` | ~6-8 GB | same |
| `factored_noise` (batch 25000) | ~20 GB | `grad_accum: 4`, ~6 GB |
| `nonergodic_two_mess3` (context 128) | ~12 GB | `grad_accum: 2`, ~6 GB |
| `paper5_noise` (2 seeds, batch 5000, 432 tokens) | not measured | `grad_accum: 2` |
| `combined` (4 seeds, context 64) | ~14 GB | `grad_accum: 2`, ~7 GB |

With 12 GB these all fit. On larger GPUs set `train.grad_accum=1` for a little more speed.

## Quick start

```bash
python -m bsg.train configs/mess3_replication.yaml
python -m bsg.plot curves   runs/mess3_replication
python -m bsg.plot geometry runs/mess3_replication --target belief   # across training, all layers concatenated
python -m bsg.plot layers   runs/mess3_replication --target belief   # one checkpoint, layer by layer
```

`geometry` takes `--layer concat` (default), `--layer final`, or a layer index (`0` = embeddings, `k` = after block k). Examples of each plot, from short test runs, are in [docs/example_plots](docs/example_plots/README.md).

To see one type of graph for many runs at once, e.g. for a sweep or a results folder in `docs/`:

```bash
python -m bsg.grid all docs/5-factor    # every graph type -> docs/5-factor/grids/<type>.png
python -m bsg.grid loss docs/5-factor   # one type; --list shows which there are
```

The panels of `curves.png` (`loss`, `refs`, `targets`, `probes`, `dimension`, `overlap`) are redrawn from `metrics.csv` with shared axes, each run with its own axis labels and key; any other figure saved in the run folders (`layers_factors`, `pca_geometry`, ...) is tiled.

Any config value can be overridden from the command line with dotted keys, including inside the process spec:

```bash
python -m bsg.train configs/combined.yaml --set train.steps=5000 process.components.1.factors.0.x=0.2
```

## How the experiments map onto the project

| Step | Config | What to look at |
|---|---|---|
| Replications | `mess3_replication`, `rrxor_replication`, `nonergodic_two_mess3`, `factored_noise` | fractal in the final layer; RRXOR only in `concat`; telescoping cones (`belief`, `weights`); factored dimension |
| Paper's 5-factor noise experiment (3 Mess3 + 2 Bloch Walk) | sweep `paper5_noise` (eps 0.5 and 0.02, batch 5000) | KL to `factored`; n95 (factored 10 vs joint up to 242) |
| Is the early `unigram` stage token-frequency guessing? | sweep `paper5_unigram` (unequal token frequencies) | `python scripts/unigram_stage.py runs/paper5_unigram`: slope on log frequency, context dependence |
| 1. Plateau length vs interaction strength | `factored_noise`, `factored_coupling`; sweeps `noise_plateau`, `coupling_plateau` | KL to `factored`; `python -m bsg.summarize docs/<sweep> --ref factored --x <key>` |
| 2. One transition or several? | `factored_two_channels` (strong channel 0→1, weak 1→2) | overlaps `factor0|factor1` vs `factor1|factor2`; per-factor R²; KL curves for steps |
| 3. Order of transitions | `combined`; sweep `combined_phase_diagram` (interaction strength × source distinguishability) | exit times at `factored` vs `frozen_source` |
| 4. Plateau escape time vs noise ([task](docs/noise_scaling_task.md), [results](docs/noise_scaling/README.md)) | `python -m bsg.theory configs/noise_scaling.yaml --eps-grid 1e-3 0.5 15 --out docs/noise_scaling/theory/theory_sharp.csv` | exact plateau gap ΔL, gradient-signal spectrum (s_1, escape modes) vs eps |
| | `python scripts/noise_scaling.py phase2` (throughput, pilot sweep `noise_scaling_pilot`, budget plan) | n95 plateau and rise, KL to `factored`; extrapolated onsets and GPU-hours |
| | `python scripts/noise_scaling.py phase3` (sweeps `noise_scaling_adam`, `noise_scaling_sgd_lrscan`, `noise_scaling_sgd`, then analysis) | finished runs; failed runs in `failed.json` |
| | `python -m bsg.scaling runs/noise_scaling_adam runs/noise_scaling_sgd --theory docs/noise_scaling/theory/theory_sharp.csv` | log-log slope of escape time vs ΔL (−0.5 mode learning, −1 free energy), with bootstrap CIs |

Sweeps run every grid point in turn and skip finished runs, so they can be restarted. Every finished run is copied with its plots (not its weights) to the sweep's `export:` folder in `docs/`:

```bash
python -m bsg.sweep configs/sweeps/coupling_plateau.yaml
python -m bsg.summarize docs/coupling_plateau --ref factored --x process.couplings.0.eps
```

## Generating processes

Defined in `bsg/processes.py`; configs describe them as nested dictionaries.

| `type` | Meaning |
|---|---|
| `mess3` (`x`, `alpha`) | 3-state, 3-token HMM with fractal belief geometry |
| `bloch_walk` (`alpha`, `beta`) | 3-dim, 4-token generalised HMM (Shai et al. 2026, App. C.1); stored with predictive vectors normalised to sum 1, which leaves sequence probabilities unchanged |
| `rrxor`, `z1r`, `coin` (`p`) | other classic examples |
| `relabel` (`process`, `perm`) | same process with tokens renamed |
| `product` (`factors`, `couplings`, `noise`, `noise_dist`) | joint process of several factors; joint token = z₁ + V₁z₂ + V₁V₂z₃ + … |
| `noisy` (`process`, `eps`, `noise_dist`) | with probability eps the token is replaced by a random other token (Shai et al. 2026, Eq. 33) |
| `nonergodic` (`components`, `weights`) | one component is drawn per sequence and generates all of it |

Large uncoupled products (V·d² > 10⁶, e.g. the paper's 5-factor process with 432 tokens and 243 states) are sampled factor by factor, then passed through the noisy channel. This is exact and much faster than the joint sampler; exact joint beliefs are still computed for evaluation.

Mess3 and Bloch Walk tokens are all equally frequent, and Eq. 33 noise keeps them so. To make **token frequencies unequal**, give `noise_dist`: with probability eps the token is then redrawn from that distribution (which may return the same token). It is a list of weights or `{type: zipf, s: 0.5, seed: 0}`. Exact beliefs and all reference predictors include it.

A **coupling** makes one factor's dynamics depend on another: for each value c of the controller, the target factor uses `(1 - eps) * base + eps * variants[c]`.

- With `control: state` the controller is the other factor's **hidden state**. It is unobserved, so beliefs become entangled and a factored representation loses information.
- With `control: token` the controller is the other factor's emitted sub-token, as in the dependency chain of Shai et al. (2026). It is observed, so beliefs still factorise exactly.

The test suite checks both claims.

Each target factor can have one controller, and couplings can be chained (see `factored_two_channels`). Using relabelled copies of the target as variants gives a strong interaction whose size is set by eps.

## Reference predictors and order parameters

Each candidate stage of learning corresponds to a predictor that can be computed exactly from the generator (`bsg/beliefs.py`):

| Reference | Behaviour |
|---|---|
| `bayes` | exact Bayes-optimal predictor |
| `unigram` | ignores context |
| `uniform` | equal probability for every token; listed only if token frequencies are unequal |
| `last_token` | uses only the latest token |
| `factored` | tracks each factor's belief separately and ignores entanglement. It applies the exact update, then projects back to a product of marginals each step (mean-field filtering). |
| `frozen_source` | nonergodic only: tracks beliefs within each source but never updates which source is active |
| `factored_frozen` | both simplifications |

`reference.json` stores KL(bayes ‖ ref) for each one: the excess loss a model would have if it implemented that reference exactly, i.e. the predicted plateau height.

At every checkpoint `metrics.csv` records, per seed:

- `kl` with target `bayes`: the excess loss.
- `kl` with other targets: KL(ref ‖ model). When this is small, the model behaves like that reference.
- `r2` / `rmse`: held-out affine probes from each layer (`0` = embeddings, `k` = after block k, `concat` = all layers) to belief targets: `belief`, `factor{f}`, `factors`, `weights`, `wsource{n}` (one cone), `source{n}`, `source{n}_factor{f}`, `source_beliefs`, `source_factors`.
- `n95` and `pr`: number of principal components for 95% of variance, and the participation ratio.
- `overlap`: overlap between the activation subspaces of factors (or sources). 0 means orthogonal, i.e. a factored representation. All targets in a group are fitted jointly, so correlated beliefs don't create false overlap.

- `unigram_static`, `context_dependence`, `context_signal`, `unigram_slope`, `unigram_r2` (only with `eval.unigram_stage: true`): whether the model predicts token frequencies and nothing else. Definitions in `bsg/unigram.py`. The same option writes `unigram_stage.npz`.
- With `eval.extras` (uncoupled products, optionally noisy; definitions in `bsg/extras.py`), quantities that were
  computed afterwards from the few weight checkpoints by `scripts/paper5_*.py` are measured at every evaluation:
  - `fisher_split` (`extras: [fisher_split]`): targets `frac:<part>` (first order, one per pair type), `phi`,
    `resid`, `step`. These are the fractions of each part of the step from `factored` to Bayes that the output has
    taken, in the Fisher metric, as in `scripts/paper5_fisher_split.py`. Also `s`, the share of the factored
    signal the model has learned (0 = uniform, 1 = all), and the fractions corrected for it: `adj:<part>`,
    `adj:all pairs` (0 = product of the exact marginals, 1 = Bayes) and `adj:resid` (`AdjustedFit` in
    `bsg/exact.py`). `adj:*` are nan where `s` < 0.05.
  - `fisher_pairs`: the same split with one part per factor pair instead of per pair type, targets
    `frac:first order`, `frac:<type>:<p>-<q>` and `resid`, plus `s` and `adj:*` as above. `extras.json` adds per pair type the sum of the pairs'
    sizes and the size of their sum (equal when the pairs are orthogonal), against the type's own size.
  - `g_shortcut` (`g_shortcut`, noisy only): targets `<proxy>/frac:proxy`, `<proxy>/frac:resid` and
    `<proxy>/resid` for proxy `g` or `g,g_prev`. They split the first-order part into what E[r | g] gives and
    the rest (`scripts/paper5_g_shortcut.py`).
  - `r2` of further targets, from every stage (`0` = embeddings, `k` = after block k), `final_ln` (after the final
    norm) and `concat`, on rows with at least 2 tokens seen:
    - `noise_probes` (noisy only): `g`, `logit_g`, `g_prev`, `r`, `logit_r`, `shift`, `corr1`;
    - `loglinear_probes`: `ls1`, `ls2`, `marg1`, per factor `ls1:f<i>` and per pair type `ls2:<kind>`.

  `extras.json` holds the exact side: part sizes, Bayes's own coefficients, the correlations and η² of r. The fits
  use `eval.extras_fit_rows` rows, at most `eval.extras_fit_cells / V` of them. They are streamed over the eval
  chunks, so no predictions are stored. Their panels (`parts`, `adjusted`, `pairs`, `shortcut`, `noise_probes`, `order1_layers`,
  `loglinear`) are added to `curves.png` and the grids when a run has them.

`per_position.npz` has KL and loss per context position at every checkpoint. `snapshots/` holds held-out probe predictions from every layer and from `concat` (set `eval.snapshot_layers`, e.g. `["final", "concat"]`, to save fewer).

## Things worth knowing

- **Loss gaps can be tiny.** With the factor parameters used in Shai et al. 2026 (Mess3, x = 0.15, alpha = 0.6), the factored predictor is only ~3e-6 (noise 0.1) to ~8e-6 (noise 0.3) nats/token worse than Bayes, so there is little pressure to leave the factored solution. Measured gaps for other settings (context 16):

  | Setting | eps 0.1 | 0.3 | 0.6 | 1.0 |
  |---|---|---|---|---|
  | state coupling, relabelled variants, Mess3 (0.15, 0.6) | 9e-7 | 1.3e-5 | 1.5e-4 | 1.1e-3 |
  | same, Mess3 (0.1, 0.8) (default in configs) | 3e-5 | 2e-4 | 1e-3 | 5.7e-3 |
  | same, Mess3 (0.05, 0.85) | 1.2e-4 | 7e-4 | 2.6e-3 | 1.2e-2 |

  The gap rises steeply with eps (local exponents between about 2 and 4), so it's worth plotting plateau lengths against the gap as well as against eps.
- **The geometry need not be in any single layer.** When distinct belief states share a next-token distribution (RRXOR, and potentially entangled factors), the final layer can drop the distinctions, and the geometry is found only in the concatenation of layers (Shai et al. 2024). The order parameters are recorded for every layer and for `concat`, and `bsg.plot layers` shows where the geometry sits at a given checkpoint. `concat` has more features than any single layer, so compare it with step 0 and the embedding layer.
- **Probe R² starts high.** At initialisation, recent-token features already predict much of the belief (R² ≈ 0.8–0.93 for Mess3). Use the layer-0 curve and step 0 as the baseline, and prefer the KL order parameters for locating transitions.
- **`bsg.summarize` thresholds are a first pass.** Entry means KL(ref ‖ model) < frac × gap; exit means excess loss < frac × gap. Check them against `curves.png` before trusting a scaling exponent.
- **Confounders.** Plateau lengths depend on `model.init_std`, `train.lr` and the optimizer as well as the interaction. The sweeps vary at least one of these; report times in lr × steps as well (`plateau_lr_steps`).
- **Finite data.** `data.dataset_size` trains on a fixed dataset instead of fresh samples, which is the setting for SLT-style Bayesian transitions in n.
- **Precision.** Everything runs in full float32 (PyTorch's default; TF32 is not enabled). Keep it that way for experiments whose loss gaps are 1e-5 nats/token or smaller, where reduced-precision matmuls could add noise comparable to the effect.
- **Sparse weights.** `eval.save_weights_per_decade: k` saves weights only at k log-spaced checkpoints per decade (plus step 0 and the final step) instead of at every checkpoint (the default).
- **Early stop.** `train.stop_after_exit: {ref: factored, frac: 0.5, margin: 0.5}` ends a run once every member's excess loss is below frac × KL(bayes ‖ ref), after margin × the steps so far more. Off by default; `done.json` records `stopped_early` and `steps_run`.
- **Sweeps.** Besides `grid`, a sweep file can list explicit `cases` (override sets crossed with the grid), e.g. a different step budget per eps. `python -m bsg.sweep ... --keep-going` records a failing run in `failed.json` and continues. With `export: <folder>` in the sweep file (or `--export <folder>`), each finished run's small files (config, metrics, references, per-position losses, process) are copied to `<folder>/<tag>` and its curves and last-checkpoint layer plots are made there (`bsg.export`; `--export-only` redoes this without training). `--shard K/N` runs every N-th job, so N sweep processes can share one GPU.
- **Speed.** `train.matmul_precision: high` trains with TF32 matmuls (Ampere and newer); evaluation always runs in full fp32. `python scripts/bench_step.py <config> [--set ...] [--compile]` times a training step with fp32, TF32, torch.compile and bf16 on the GPU.
- **Speed.** On Linux with CUDA, `--set train.compile=true` usually speeds up small models (not recommended on Windows). Evaluation cost grows with `eval.n_sequences`, `eval.probe_rows` and the number of checkpoints (`eval.dense_until`, `eval.per_decade`).
- **LLC.** `bsg.model.SingleModel(ensemble, member)` wraps one seed as an ordinary `nn.Module` mapping (batch, seq) tokens to logits, which is what devinterp's LLC estimators expect. Checkpoints are in `runs/<name>/checkpoints/`. LLC tracking isn't built in yet.

## Layout

```
bsg/processes.py   generating processes (numpy)
bsg/beliefs.py     sampling, exact filtering, reference predictors, probe targets
bsg/model.py       transformer with an ensemble dimension; optimisers
bsg/analysis.py    order parameters at each checkpoint
bsg/unigram.py     is an early stage pure token-frequency guessing?
bsg/exact.py       exact noisy-product filter, parts of the step from factored to Bayes (numpy)
bsg/extras.py      eval.extras: those parts and further probes at every evaluation
bsg/train.py       training loop and outputs
bsg/sweep.py       grids of runs
bsg/plot.py        curves and geometry figures
bsg/grid.py        one type of graph for many runs at once
bsg/labels.py      names of runs in figures: factors with parameters, epsilon
bsg/export.py      copy a finished run's small files and plots to a results folder
bsg/summarize.py   plateau / transition times across runs
bsg/theory.py      exact plateau quantities vs noise (loss gap, gradient-signal spectrum)
bsg/scaling.py     escape-time definitions, censoring, scaling fits, sweep budget planning
scripts/           multi-stage experiment runners (noise_scaling.py)
configs/           experiment configs; configs/sweeps/ grids
docs/example_plots/  example figures from short test runs
tests/             pytest suite
```

Conventions: `beliefs[:, t]` is the belief after t tokens. With `data.bos: true`, input position t has seen t tokens. Without BOS (as in Shai et al. 2024), it has seen t + 1 tokens, starting from the stationary distribution.

## Licence

MIT. See [LICENSE](LICENSE).
