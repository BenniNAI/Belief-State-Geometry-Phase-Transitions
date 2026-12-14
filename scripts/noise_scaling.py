"""Run the noise-scaling study (docs/noise_scaling_task.md) stage by stage.

    python scripts/noise_scaling.py throughput   # 200-step runs: s/step and peak memory (minutes)
    python scripts/noise_scaling.py fitcheck     # eps = 0 fitting precision for 3 factor settings (diagnostic)
    python scripts/noise_scaling.py window       # large-eps pilot: plateau before escape where gap > fitting error?
    python scripts/noise_scaling.py pilot        # Phase 2 pilot sweep (largest + smallest eps, 2 seeds)
    python scripts/noise_scaling.py plan         # pilot onsets -> step budgets, rewrites the Adam sweep file
    python scripts/noise_scaling.py adam         # Phase 3 Adam sweep (eps grid x 2 lr x 4 seeds)
    python scripts/noise_scaling.py sgd          # SGD lr scan, pick lr, write + run the SGD sweep
    python scripts/noise_scaling.py analyze      # Phase 4: times, fits, plots -> docs/noise_scaling/
    python scripts/noise_scaling.py phase2       # throughput + pilot + plan, then stop for review
    python scripts/noise_scaling.py phase3       # adam + sgd + analyze
    python scripts/noise_scaling.py all          # everything, without stopping

Run from the repository root. Every training stage is a restartable sweep: finished runs are
skipped, and a failing run (e.g. NaN at a too-large SGD lr) is recorded in failed.json without
stopping the others. Finished runs, also earlier ones, are exported (small files and plots,
bsg.export) to docs/noise_scaling/<stage>/<run>/. Before each sweep the script prints the remaining
number of runs and, once `throughput` has been run, an estimate of the training time.
Extra KEY=VALUE overrides after `--` go to every training run, e.g. `-- device=cuda:1`.

Batch size and memory: `--batch B` trains every run of every stage at batch B (default: the 5000
in configs/noise_scaling.yaml) and keeps that batch's runs, written sweep files and analysis in
their own folders (runs/b<B>/, configs/sweeps/b<B>/, docs/noise_scaling/b<B>/), so studies at
different batch sizes never mix. Pass the same --batch to every stage of one study.
`--micro N` caps the sequences per micro-batch summed over seeds (n_seeds x B / grad_accum); the
runner picks the smallest grad_accum that fits. ~3.3 GB per 10000 sequences: the default 12500
(~4 GB) suits an 8 GB GPU, 25000 (~8 GB) a 16 GB one.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.scaling import load_theory, pick_lr, plan, theory_at, write_sweep, _round_steps  # noqa: E402
from bsg.config import load_config  # noqa: E402
from bsg.sweep import expand  # noqa: E402

PY = sys.executable
THEORY = "docs/noise_scaling/theory/theory_sharp.csv"
GRID = [0.002, 0.00278, 0.00386, 0.00537, 0.00746, 0.0104, 0.0144, 0.02]
SGD_GRID = [0.00278, 0.00537, 0.0104, 0.02]
LRS = [2.5e-4, 5e-4]  # default Adam lr arm; `--lrs 5e-4 1e-3` if the 1e-3 pilot works
SW = "configs/sweeps"  # pilot and lr-scan sweep files (fixed)
OUT_SW = "configs/sweeps"  # where `plan` / `sgd` write the Adam / SGD sweep files (--sweep-dir)
RUNS = Path("runs")  # --out-dir
EXTRA: list[str] = []  # extra KEY=VALUE overrides for every run


def sh(*cmd, check=True):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if ARGS.dry_run:
        return 0
    if not isinstance(sys.stdout, _Tee):
        return subprocess.run([str(c) for c in cmd], cwd=ROOT, check=check).returncode
    # output is being logged: pass the child's output through our (teed) stdout
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=env, text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
    if check and proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return proc.returncode


class _Tee:
    """Write to the terminal and a log file at the same time (used to keep `plan`'s output)."""

    def __init__(self, stream, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream, self.file = stream, open(path, "w", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def _exit_note(rc: int) -> str:
    if rc == 3221225477:  # 0xC0000005, seen with CUDA on Windows when Python shuts down
        return "exit code 0xC0000005 (access violation at interpreter shutdown)"
    return f"exit code {rc}"


def sh_train(*cmd, done: list[Path]):
    """Run a training command and judge success by its outputs (done.json), not the exit code:
    on Windows + CUDA the interpreter can crash while shutting down after a run has finished."""
    rc = sh(*cmd, check=False)
    if ARGS.dry_run or rc == 0:
        return
    missing = [d for d in done if not (d / "done.json").exists() and not (d / "failed.json").exists()]
    if missing:
        raise SystemExit(f"training command failed ({_exit_note(rc)}); unfinished: "
                         + ", ".join(str(m) for m in missing))
    print(f"  note: {_exit_note(rc)} after all runs had finished; outputs are complete, continuing", flush=True)


def _batch() -> int:
    return int(load_config(ROOT / "configs" / "noise_scaling.yaml", EXTRA)["data"]["batch_size"])


def _accum(n_seeds: int) -> int:
    """Smallest grad_accum dividing the batch with n_seeds x batch / grad_accum <= --micro."""
    B = _batch()
    for a in range(1, B + 1):
        if B % a == 0 and n_seeds * B / a <= ARGS.micro:
            return a
    return B


def _sets(n_seeds: int | None = None):
    acc = [f"train.grad_accum={_accum(n_seeds)}"] if n_seeds else []
    return ["--set", f"out_dir={RUNS.as_posix()}", *acc, *EXTRA]


def _main_sweep(name: str) -> str:
    """The Adam / SGD sweep file: the one written by plan/sgd if present, else the shipped one."""
    p = Path(OUT_SW) / name
    return p.as_posix() if (ROOT / p).exists() else f"{SW}/{name}"


def _export(sweep_name: str) -> str:
    """docs folder of a sweep's finished runs: noise_scaling_pilot -> <analysis-out>/pilot. Passed
    explicitly to every sweep, so studies at different batch sizes stay apart here too."""
    return (Path(ARGS.analysis_out) / sweep_name.removeprefix("noise_scaling_")).as_posix()


def _base_from(sweep_dir: str) -> str:
    """Path of configs/noise_scaling.yaml as seen from a sweep file in sweep_dir."""
    target, d = ROOT / "configs" / "noise_scaling.yaml", (ROOT / sweep_dir).resolve()
    if ROOT.resolve() in d.parents or d == ROOT.resolve():
        return Path(os.path.relpath(target, d)).as_posix()
    return target.resolve().as_posix()


def _throughput(batch: int | None = None):
    """(training seconds per member per sequence per step, eval seconds per member per checkpoint)
    from the throughput runs; the slowest measured shape is used. Measurements at `batch` are
    preferred; otherwise all are used, assuming time scales linearly with sequences per step."""
    import yaml

    vals = []
    for d in (ROOT / RUNS / "noise_scaling_throughput").rglob("done.json"):
        dj = json.load(open(d))
        meta = json.load(open(d.parent / "meta.json"))
        cfg = yaml.safe_load(open(d.parent / "config.yaml"))
        E, B = int(cfg["train"]["n_seeds"]), int(cfg["data"]["batch_size"])
        vals.append((B, dj["train_seconds_per_step"] / (E * B), dj["eval_seconds"] / max(1, meta["n_checkpoints"]) / E))
    if not vals:
        return None
    same = [v for v in vals if v[0] == batch]
    use = same or vals
    return float(np.max([v[1] for v in use])), float(np.max([v[2] for v in use])), bool(same)


def estimate(sweep: str) -> float:
    """Print (and return, in seconds) the estimated time of the unfinished runs of a sweep."""
    from bsg.config import checkpoint_steps

    jobs = expand(ROOT / sweep, [f"out_dir={RUNS.as_posix()}", *EXTRA])
    todo = [j for j in jobs if not (ROOT / j["out_dir"] / j["name"] / "done.json").exists()]
    msg = f"{sweep}: {len(todo)} of {len(jobs)} runs to do"
    early = any(j["train"].get("stop_after_exit") for j in todo)
    sec = 0.0
    tp = _throughput(int(todo[0]["data"]["batch_size"])) if todo else None
    if tp and todo:
        s_seq, s_eval, measured = tp
        for j in todo:
            E, B, T, ec = (int(j["train"]["n_seeds"]), int(j["data"]["batch_size"]), int(j["train"]["steps"]),
                           j["eval"])
            n_ck = len(checkpoint_steps(T, int(ec["dense_until"]), int(ec["per_decade"]), ec.get("every")))
            sec += E * (B * T * s_seq + n_ck * s_eval)
        msg += (f", estimated {'at most ' if early else ''}{sec / 3600:.1f} GPU-hours ({sec / 86400:.1f} days) "
                f"from the throughput runs" + ("" if measured else " at another batch size (scaled linearly)")
                + (" (runs stop early after escaping)" if early else ""))
    elif todo:
        msg += " (run `throughput` first for a time estimate)"
    print(msg, flush=True)
    return sec


def sweep(path: str):
    estimate(path)
    jobs = expand(ROOT / path, [f"out_dir={RUNS.as_posix()}", *EXTRA])
    seeds = {int(j["train"]["n_seeds"]) for j in jobs}
    sets = _sets(max(seeds))  # grad_accum for the largest ensemble in the sweep (they are all equal here)
    print(f"  batch {_batch()}, grad_accum {_accum(max(seeds))} ({max(seeds)} seeds)", flush=True)
    outs = [ROOT / j["out_dir"] / j["name"] for j in jobs]
    sh_train(PY, "-m", "bsg.sweep", path, "--keep-going", "--export", _export(Path(path).stem), *sets, done=outs)


# ----------------------------------------------------------------------------- stages
def stage_throughput():
    """200 steps at the pilot shape (2 seeds) and the sweep shape (4 seeds), at the batch size in use
    and with grad_accum from --micro. Measurements are kept per batch size (subfolder b<batch>)."""
    batch = _batch()
    for tag, sets in ((f"b{batch}/seeds2", ["train.n_seeds=2", f"train.grad_accum={_accum(2)}"]),
                      (f"b{batch}/seeds4", ["train.n_seeds=4", f"train.grad_accum={_accum(4)}"])):
        out = RUNS / "noise_scaling_throughput" / tag
        if (ROOT / out / "done.json").exists():
            print(f"  {tag}: already measured (delete {out} to redo)")
        else:
            sh_train(PY, "-m", "bsg.train", "configs/noise_scaling.yaml", "--out", out,
                     "--name", f"noise_scaling_throughput/{tag}", "--set", "train.steps=200", "eval.dense_until=0",
                     "eval.per_decade=0", "eval.save_weights=false", *sets, *EXTRA, done=[ROOT / out])
        if not ARGS.dry_run:
            dj = json.load(open(ROOT / out / "done.json"))
            print(f"  {tag}: {dj['train_seconds_per_step']:.3f} s/step, eval {dj['eval_seconds'] / 2:.1f} s/checkpoint, "
                  f"peak GPU memory {dj.get('peak_gpu_memory_gb', float('nan')):.2f} GB")
    if ARGS.dry_run:
        return
    print("\nEstimated time of the remaining stages with the current sweep files (steps as configured;")
    print("`plan` replaces the Adam budgets after the pilot, `sgd` the SGD ones after its lr scan):")
    total = 0.0
    for sw in (f"{SW}/noise_scaling_pilot.yaml", _main_sweep("noise_scaling_adam.yaml"),
               f"{SW}/noise_scaling_sgd_lrscan.yaml", _main_sweep("noise_scaling_sgd.yaml")):
        total += estimate(sw)
    print(f"total: at most {total / 3600:.1f} GPU-hours ({total / 86400:.1f} days); runs that escape stop early, "
          f"typically well before their budget", flush=True)


def stage_pilot():
    sweep(f"{SW}/noise_scaling_pilot.yaml")
    for run in sorted((RUNS / "noise_scaling_pilot").glob("*/metrics.csv")):
        sh(PY, "-m", "bsg.plot", "curves", run.parent, check=False)


def stage_plan():
    """Pilot onsets -> step budget per (eps, lr); rewrites configs/sweeps/noise_scaling_adam.yaml.
    Everything it prints is also saved to <out-dir>/noise_scaling_pilot/scaling/plan.txt."""
    _logged(RUNS / "noise_scaling_pilot" / "scaling" / "plan.txt", _stage_plan)


def _logged(log: Path, fn):
    """Run fn() with everything printed (including by subprocesses) also saved to `log`."""
    if ARGS.dry_run:
        return fn()
    stdout = sys.stdout
    sys.stdout = _Tee(stdout, ROOT / log)
    try:
        return fn()
    finally:
        sys.stdout.file.close()
        sys.stdout = stdout
        print(f"(output saved to {log})", flush=True)


def _stage_plan():
    sh(PY, "-m", "bsg.scaling", RUNS / "noise_scaling_pilot", "--theory", THEORY,
       "--out", RUNS / "noise_scaling_pilot" / "scaling", check=False)
    rc = sh(PY, "-m", "bsg.scaling", "plan", RUNS / "noise_scaling_pilot", "--theory", THEORY,
            "--eps", *GRID, "--lrs", *ARGS.lrs, "--n-seeds", 4, "--slope", ARGS.slope, "--safety", ARGS.safety,
            "--max-steps", ARGS.max_steps, "--write", f"{OUT_SW}/noise_scaling_adam.yaml", "--base", _base_from(OUT_SW),
            "--export", _export("noise_scaling_adam"),
            "--set", "train.n_seeds=4", f"train.grad_accum={_accum(4)}", f"data.batch_size={_batch()}", check=False)
    if rc:
        raise SystemExit("plan failed (see above); the Adam sweep file was not changed. Look at the pilot curves, "
                         "run the pilot longer if it shows no onset, then rerun `plan`.")
    if not ARGS.dry_run:
        estimate(f"{OUT_SW}/noise_scaling_adam.yaml")


def stage_adam():
    sweep(_main_sweep("noise_scaling_adam.yaml"))


def stage_sgd():
    sweep(f"{SW}/noise_scaling_sgd_lrscan.yaml")
    if ARGS.dry_run:
        sweep(_main_sweep("noise_scaling_sgd.yaml"))
        return
    lr, rows = pick_lr(RUNS / "noise_scaling_sgd_lrscan")
    for r in rows:
        print(f"  lr {r['lr']:g}: failed={r['failed']} reached_plateau={r['reached_plateau']} "
              f"t_entry~{r['t_entry_median']:.0f} t_onset~{r['t_onset_median']:.0f}")
    if lr is None:
        print("WARNING: no SGD learning rate in the scan reached the factored plateau, so the SGD sweep was not run. "
              "Widen the scan or run it longer (configs/sweeps/noise_scaling_sgd_lrscan.yaml), and report this.")
        return
    chosen = next(r for r in rows if r["lr"] == lr)
    th = load_theory(ROOT / THEORY)
    eps0 = 0.02
    dl0 = theory_at(th, eps0)["dL_tok"]
    table = []
    if np.isfinite(chosen["t_onset_median"]):
        t0 = chosen["t_onset_median"]
        how = f"3 x onset predicted with slope -1 vs dL_tok from the scan's onset ({t0:.0f} steps at eps {eps0})"
        for e in SGD_GRID:
            need = 3 * t0 * (theory_at(th, e)["dL_tok"] / dl0) ** -1
            table.append({"eps": e, f"steps_lr{lr:g}": int(min(ARGS.max_steps, _round_steps(max(need, 20_000))))})
    else:
        how = (f"no onset within the scan's steps at lr {lr:g}; using {ARGS.sgd_steps} steps everywhere. SGD may be "
               f"much slower than Adam: expect censored runs and report this (do not switch to momentum).")
        print("WARNING:", how)
        table = [{"eps": e, f"steps_lr{lr:g}": ARGS.sgd_steps} for e in SGD_GRID]
    hdr = (f"# Phase 3 SGD sweep: plain SGD (momentum 0), 4 seeds. Written by scripts/noise_scaling.py sgd.\n"
           f"# lr {lr:g} = largest lr in the scan that was stable and reached the factored plateau.\n"
           f"# Steps: {how}\n")
    (ROOT / OUT_SW).mkdir(parents=True, exist_ok=True)
    write_sweep(ROOT / OUT_SW / "noise_scaling_sgd.yaml", _base_from(OUT_SW), "noise_scaling_sgd", table, [lr],
                {"train.n_seeds": 4, "train.grad_accum": _accum(4), "data.batch_size": _batch(),
                 "train.optimizer": "sgd", "train.momentum": 0.0}, hdr, _export("noise_scaling_sgd"))
    sweep(f"{OUT_SW}/noise_scaling_sgd.yaml")


def stage_window():
    """Large-eps pilot (sharp eps 0.08 and 0.2, intermediate eps 0.2): does the model reach the
    factored plateau before it escapes once the gap is above its fitting error? Curves per run, plus
    a summary table saved to <analysis-out>/window/ (summary.txt, summary.csv)."""
    sweep(f"{SW}/noise_scaling_window.yaml")
    for run in sorted((RUNS / "noise_scaling_window").glob("*/metrics.csv")):
        sh(PY, "-m", "bsg.plot", "curves", run.parent, check=False)
    out = Path(ARGS.analysis_out) / "window"
    _logged(out / "summary.txt", lambda: sh(PY, "-m", "bsg.scaling", "summary", RUNS / "noise_scaling_window",
                                            "--out", out, check=False))


def stage_fitcheck():
    """Fitting precision at eps = 0 for the sharp, intermediate and paper factor settings, compared
    with each setting's theory gaps (docs/noise_scaling/theory/theory_<setting>.csv)."""
    sweep(f"{SW}/noise_scaling_fitcheck.yaml")
    sh(PY, "-m", "bsg.scaling", "fitcheck", RUNS / "noise_scaling_fitcheck", "--theory-dir", "docs/noise_scaling/theory",
       "--out", Path(ARGS.analysis_out) / "fitcheck")


def stage_analyze():
    dirs = [d for d in (RUNS / "noise_scaling_adam", RUNS / "noise_scaling_sgd") if d.exists() or ARGS.dry_run]
    sh(PY, "-m", "bsg.scaling", *dirs, "--theory", THEORY, "--out", ARGS.analysis_out)


STAGES = {"throughput": stage_throughput, "fitcheck": stage_fitcheck, "window": stage_window, "pilot": stage_pilot, "plan": stage_plan, "adam": stage_adam,
          "sgd": stage_sgd, "analyze": stage_analyze}
GROUPS = {"phase2": ["throughput", "pilot", "plan"], "phase3": ["adam", "sgd", "analyze"],
          "all": ["throughput", "pilot", "plan", "adam", "sgd", "analyze"]}


def main(argv=None):
    global ARGS, EXTRA, RUNS, OUT_SW
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        argv, EXTRA = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=list(STAGES) + list(GROUPS))
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--slope", type=float, default=-1.0, help="hypothesis used for step budgets (plan)")
    ap.add_argument("--safety", type=float, default=3.0, help="steps = safety x predicted onset (plan)")
    ap.add_argument("--max-steps", type=int, default=2_000_000, help="cap per run; capped runs may be censored")
    ap.add_argument("--lrs", nargs="+", type=float, default=LRS, help="Adam lr arm written by `plan`")
    ap.add_argument("--sgd-steps", type=int, default=200_000, help="SGD steps if the scan shows no onset")
    ap.add_argument("--batch", type=int, default=None,
                    help="batch size for every run (default: configs/noise_scaling.yaml); separate folders per batch")
    ap.add_argument("--micro", type=int, default=12_500,
                    help="max sequences per micro-batch over all seeds (12500 ~ 4 GB for 8 GB GPUs; 25000 for 16 GB)")
    ap.add_argument("--out-dir", default=None, help="root for run outputs (default runs/, or runs/b<batch>)")
    ap.add_argument("--sweep-dir", default=None,
                    help="where plan/sgd write the main sweep files (default configs/sweeps[/b<batch>])")
    ap.add_argument("--analysis-out", default=None,
                    help="where analyze writes CSVs and plots, and finished runs are exported "
                         "(default docs/noise_scaling[/b<batch>])")
    ARGS = ap.parse_args(argv)
    sub = f"/b{ARGS.batch}" if ARGS.batch else ""
    if ARGS.batch:
        EXTRA = [f"data.batch_size={ARGS.batch}", *EXTRA]
    ARGS.out_dir = ARGS.out_dir or f"runs{sub}"
    ARGS.sweep_dir = ARGS.sweep_dir or f"configs/sweeps{sub}"
    ARGS.analysis_out = ARGS.analysis_out or f"docs/noise_scaling{sub}"
    RUNS, OUT_SW = Path(ARGS.out_dir), ARGS.sweep_dir
    print(f"batch {_batch()}; runs in {RUNS.as_posix()}/, sweep files written to {OUT_SW}/, "
          f"analysis in {ARGS.analysis_out}/", flush=True)
    for s in ARGS.stages:
        for st in GROUPS.get(s, [s]):
            print(f"\n=== {st} ===", flush=True)
            STAGES[st]()


ARGS = None
if __name__ == "__main__":
    main()
