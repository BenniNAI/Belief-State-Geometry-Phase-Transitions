# Belief state geometry

Small transformers trained on hidden-Markov-model data, and order parameters of how the belief geometry
is learned. [README.md](README.md) explains the experiments, configs, metrics and module layout.

## Every run setup writes its results to docs/

`runs/` is git-ignored and lives on the GPU machine, so a result that is only there is lost to everyone
else. Every run setup (a sweep file, a single run, a multi-stage script) must put its graphs and the small
files behind them into a fitting folder in `docs/`, without a manual copy step.

**Where.** `docs/<study>/<sweep or question>/<run>/`, e.g. `docs/5-factor/gap/b2_eps0.2/`. Use the folder of
the study the runs belong to; make a new one, with a `README.md`, only for a new study. Never write results
to the repository root or next to the code.

**How.**
- Sweeps: set `export: docs/<study>/<sweep>` in the sweep file and give cases a short readable `_tag` (it
  becomes the folder name; `_export` overrides it). Each finished run is then exported by `bsg.export`.
  `tests/test_sweep_exports.py` checks that every sweep has such a folder and that no two runs share one.
- Single runs: `python -m bsg.export runs/<name> docs/<study>/<name>` is part of the setup; put it in the run
  instructions right after the training command.
- Scripts: give them an output option that defaults to the `docs/` folder. A per-run analysis saves its
  figure and data in the run folder and copies both to that run's `docs/` folder, as
  `scripts/paper5_loglinear_probes.py` does.

**What.** Per run: `config.yaml`, `done.json`, `metrics.csv`, `reference.json`, `process.json`,
`train_log.csv`, `per_position.npz`, every figure of the run, and the CSV/JSON/NPZ each figure is drawn from,
so it can be redrawn without the weights. Per study: figures and tables that compare runs. If a run writes a
new small file, add it to `FILES` in `bsg/export.py`. Weights (`checkpoints/`) and `snapshots/` stay in `runs/`.

**Then** draw the grids (below) and describe the results in the study's `README.md`, with the commands that
reproduce them.

## Grid views: one graph for all runs

```bash
python -m bsg.grid all docs/<study>          # every graph type -> docs/<study>/grids/<type>.png
python -m bsg.grid loss docs/5-factor        # one type
python -m bsg.grid --list docs/5-factor      # which types there are
```

Redraw them whenever runs are added to a study or their figures change. When adding a graph type:
- A per-run figure saved as `<run>/<type>.png` (or `<type>_step<N>.png`) gets a tiled grid automatically.
- A curve computed from `metrics.csv` should be a panel in `PANELS` in `bsg/plot.py` (a draw function and a
  function listing its curves). It then appears in `curves.png` and gets a grid with shared axes.
- Every panel needs axis labels and a key of its curves or colours. Panels from `PANELS` get both in the
  grid; a tiled figure must contain them itself, or be explained in `image_key` in `bsg/grid.py`.
- The grid of CEV curves (`grids/pca_cev_grid.png/.gif`) is separate: `python scripts/paper5_pca_geometry.py --grid-only [--gif]`.

## Labels in figures

Every figure says which factors with which parameters, and which epsilon, it shows, e.g.
`3 Mess3 (x=0.15, α=0.6) + 2 Bloch (α=1, β=3), ε = 0.5`. Folder, sweep and tag names (`gap`, `plateau`,
`b2_eps0.2`) never appear in a figure. Take the text from `bsg/labels.py`:
- one run: `run_label(run)`; several runs in one figure: `run_labels(runs)`, which also tells runs of the
  same process apart (by a differing training setting such as the learning rate, else `run 1`, `run 2`);
- many runs not shown one by one: `study_label(runs)`; narrow panels: `two_lines(label)`.

## Tests

`python -m pytest -q` from the repository root. Most tests need PyTorch; `tests/test_grid.py` and `tests/test_labels.py` do not.
