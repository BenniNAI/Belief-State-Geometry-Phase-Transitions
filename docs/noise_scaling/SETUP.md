# Running the noise-scaling study on a Windows GPU machine

Step-by-step instructions from a fresh machine to the pilot results. All commands are for
**PowerShell**, run from the repository folder unless stated otherwise. Background on the study:
[README.md](README.md) (results so far) and [../noise_scaling_task.md](../noise_scaling_task.md) (task).

## 1. Prerequisites

- **NVIDIA GPU with a current driver.** Check that it is visible and which CUDA version the driver
  supports:
  ```powershell
  nvidia-smi
  ```
  Note the **"CUDA Version: X.Y"** in the top right; it is the newest CUDA the driver can run. If
  `nvidia-smi` is not found, or the version is below 12.6, install the latest driver from NVIDIA first.
- **Git.**
- **Python 3.12 or 3.13** (64-bit) from python.org. Newer versions also work, but with Python 3.15
  we saw Python crash with exit code 0xC0000005 after every run had finished. That crash is harmless
  (the runner checks the outputs, not the exit code), but 3.12/3.13 avoid it.
- **Disk space:** plan for ~20 GB free for one batch size (runs, evaluation snapshots, sparse weights).

## 2. Get the code

Put the repository **outside** ownCloud/OneDrive/Dropbox. Synced folders can make files
"online-only" (pip then fails with `[Errno 22] Invalid argument`) and would upload gigabytes of run
outputs.

```powershell
cd C:\
```
```powershell
git clone https://github.com/BenniNAI/Belief-State-Geometry-Phase-Transitions.git bsg
```
```powershell
cd C:\bsg
```
```powershell
git checkout noise-scaling
```

If the repository already exists on the machine, update it instead:
```powershell
git checkout noise-scaling
```
```powershell
git pull
```

## 3. Python environment (once per machine)

Create a virtual environment in the repository folder. If several Pythons are installed,
`py -3.13` picks a specific one (`py -0p` lists them).

```powershell
py -3.13 -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow local scripts once, then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The prompt now starts with `(.venv)`. **Everything below needs the venv active.** Activation only
lasts for that terminal window; in every new window run `.venv\Scripts\Activate.ps1` again from the
repository folder.

### PyTorch with CUDA

Plain `pip install torch` gives a CPU-only build on Windows. Install from PyTorch's index, choosing
the build at or below the driver's CUDA version from step 1:

| `nvidia-smi` shows | Index | Note |
|---|---|---|
| 13.0 or newer | `cu130` | |
| 12.8 – 12.9 | `cu128` | minimum for RTX 50-series (5070, 5080, …) |
| 12.6 – 12.7 | `cu126` | not for RTX 50-series |

For example, with `cu128`:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```
If a CPU-only torch was installed earlier in this venv, remove it first with `pip uninstall torch`.
The current exact command is also on https://pytorch.org/get-started/locally/.

### Remaining packages

```powershell
pip install -r requirements.txt
```
If this fails with `[Errno 22] Invalid argument`, the file is an online-only placeholder of a sync
client (see step 2), or install the four packages directly:
```powershell
pip install "numpy>=1.24" "pyyaml>=6.0" "matplotlib>=3.7" "pytest>=7.0"
```

### Check

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: a version ending in `+cu128` (or the build you chose), `True`, and the GPU's name. `False` or
`+cpu` means the CPU build was installed: `pip uninstall torch` and repeat the PyTorch step.

Optional, about a minute:
```powershell
pytest -q
```
All tests should pass except `test_grad_accum_matches_full_batch[adam]`, a known over-strict test
(Adam magnifies rounding differences between split and unsplit batches to ~1e-5, the tolerance is
1e-5); it does not affect the experiments.

## 4. Before each session

```powershell
cd C:\bsg
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
git pull
```

On a laptop: plugged in, sleep set to "never" (Windows Settings → System → Power), no pending Windows
update restarts. A run that is interrupted restarts from step 0; finished runs are skipped when a stage
is started again.

## 5. Choose batch size and memory setting

Every stage takes the same two options; use the **same values for every stage of one study**:

- `--batch B`: batch size of every run. Each batch size gets its own folders (`runs\b<B>\`,
  `configs\sweeps\b<B>\`, `docs\noise_scaling\b<B>\`), so studies at different batch sizes never mix.
  The paper used 25000; the default study uses 5000 (about 5x faster per step).
- `--micro N`: the most sequences one micro-batch may hold, summed over seeds. Memory is about
  3.3 GB per 10,000 sequences; the runner picks the gradient accumulation to stay under N.

| GPU memory | `--micro` |
|---|---|
| 8 GB (e.g. RTX 5070 Laptop) | `12500` (default) |
| 16 GB (e.g. RTX 5080) | `25000` |
| 24 GB or more | `40000` |

`--dry-run` on any command prints what would run without training anything.

## 6. Phase 2: throughput, pilot, plan

Examples for a 16 GB GPU; replace the numbers for your setup.

**Throughput** (two 200-step runs, a few minutes):
```powershell
python scripts/noise_scaling.py throughput --batch 25000 --micro 25000
```
It prints seconds per step and peak GPU memory for 2 and 4 seeds, then the estimated time of every
stage (an upper bound: runs stop early once they have escaped the plateau). Nothing is printed
between step 0 and step 200; check `nvidia-smi` in a second window if in doubt.

**Pilot and plan** (hours; three runs: eps 0.02 and 0.002 at Adam lr 5e-4, eps 0.02 at lr 1e-3):
```powershell
python scripts/noise_scaling.py pilot plan --batch 25000 --micro 25000
```
`plan` prints one line per pilot run (failed? reached the factored plateau? n95 plateau, onset,
escape, stopped early?), then the extrapolated step budget of the main Adam sweep and its time, and
writes the sweep file `configs\sweeps\b25000\noise_scaling_adam.yaml`. Everything it prints is also
saved to `runs\b25000\noise_scaling_pilot\scaling\plan.txt`. `plan` only reads the pilot runs, so it
can be rerun at any time without training.

For batch 5000 the same with `--batch 5000`. Run studies one after the other, not in parallel on one
GPU.

**Send back for review** before starting Phase 3:
- `runs\b<B>\noise_scaling_pilot\scaling\plan.txt` (the output of `plan`);
- the `curves.png` of each pilot run in `runs\b<B>\noise_scaling_pilot\*\`;
- `runs\b<B>\noise_scaling_pilot\scaling\scaling.csv`.

If the pilot at eps 0.02 shows no onset, `plan` stops without writing anything and says so; the pilot
then needs more steps (`configs\sweeps\noise_scaling_pilot.yaml`).

### Fitting-precision check (eps = 0)

The batch-5000 pilot showed that the model keeps fitting the factored solution for a long time
(excess loss falling ~ t^-0.5) and only resolves the plateau if its fitting error drops below the
gap. This diagnostic measures the fitting error alone, at eps = 0 (no noise, so factored = Bayes), for
three Mess3 settings: sharp (x 0.05, alpha 0.85), intermediate (0.1, 0.8) and the paper's (0.15, 0.6).
Three runs, 2 seeds, 30k steps each (about 1.5 h per run on an RTX 5070 laptop at batch 5000):
```powershell
python scripts/noise_scaling.py fitcheck --batch 5000
```
It prints the fitting error per setting at 1k / 10k / 30k steps with its power-law exponent, and a
table of how many steps it would take (extrapolated) until the error is below half the gap, for
eps from 0.002 to 0.3. Output: `docs\noise_scaling\b5000\fitcheck\` (`fitcheck.csv`,
`fitcheck_resolve.csv`, `fitcheck.png`); send these back. Use the same `--batch` / `--micro` as the
study it is meant for.

### Large-eps pilot

The fitting check showed that the error drops below the gap in a feasible number of steps only at
eps above about 0.05 (sharp factors). This pilot tests that range: does the model first settle on
the factored plateau and only then escape? Three runs, 2 seeds each, early stopping on:
- sharp at eps 0.08 (up to 60k steps);
- sharp at eps 0.2 (up to 30k steps);
- intermediate at eps 0.2 (up to 60k steps).

At most about 7.5 h on an RTX 5070 laptop at batch 5000:
```powershell
python scripts/noise_scaling.py window --batch 5000
```
It draws `curves.png` in each run folder (`runs\b5000\noise_scaling_window\<setting>\`) and prints
one line per run, saved to `docs\noise_scaling\b5000\window\` (`summary.txt`, `summary.csv`). Send
back that folder and the three `curves.png`. A run that is interrupted can be restarted with the
same command; finished runs are skipped.

## 7. Phase 3 and analysis (after the review)

Choose the Adam learning-rate arm when planning: if the lr 1e-3 pilot run was stable, reached the
plateau and escaped, `{5e-4, 1e-3}` is about half the cost of the default `{2.5e-4, 5e-4}`:
```powershell
python scripts/noise_scaling.py plan --batch 25000 --micro 25000 --lrs 5e-4 1e-3
```
Then the main sweeps and the analysis:
```powershell
python scripts/noise_scaling.py phase3 --batch 25000 --micro 25000
```
`phase3` runs the Adam sweep, the SGD learning-rate scan (it picks the lr and writes the SGD sweep),
the SGD sweep and the analysis. Each stage can also be run alone: `adam`, `sgd`, `analyze`. Results
end up in `docs\noise_scaling\b<B>\` (`scaling.csv`, `scaling_fits.csv`, plots).

## 8. Where things are

| What | Where | In git? |
|---|---|---|
| Training runs (metrics, snapshots, weights) | `runs\b<B>\…` | no (`runs/` is ignored) |
| Throughput measurements | `runs\b<B>\noise_scaling_throughput\` | no |
| Sweep files written by `plan` / `sgd` | `configs\sweeps\b<B>\` | yes, commit them |
| Analysis CSVs and plots | `docs\noise_scaling\b<B>\` | yes, commit them |

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `note: exit code 0xC0000005 … outputs are complete, continuing` | Python crashed while shutting down after the run finished. Harmless. Python 3.12/3.13 avoids it. |
| `CUDA out of memory` | Lower `--micro` (e.g. 25000 → 12500) and start the stage again; finished runs are skipped. |
| `No module named torch`, or training on CPU | The venv is not active (`.venv\Scripts\Activate.ps1`), or the CPU build of torch is installed (step 3). |
| `no kernel image is available` | PyTorch build too old for the GPU; RTX 50-series needs `cu128` or newer. |
| `[Errno 22] Invalid argument` when opening a file | Online-only file in a synced folder; keep files on the device or move the repository out (step 2). |
| A run shows `FAILED` and a `failed.json` | That run diverged or crashed; the others continue. Expected for too-large SGD learning rates in the scan. Starting the stage again retries it. |
| Estimates say "at another batch size (scaled linearly)" | No throughput measurement at this batch yet; run `throughput` with the same `--batch`. |
