"""Copy a finished run's small files to a results folder and make its plots there.

    python -m bsg.export RUN_DIR DEST_DIR

Copies config.yaml, done.json, metrics.csv, reference.json, train_log.csv, per_position.npz,
unigram_stage.npz (if recorded) and process.json (not weights or snapshots), writes DEST_DIR/curves.png, and makes the per-layer plots
of the last checkpoint (`layers` for `belief`, and `factors` for factored processes) from the run's
snapshots, copying them over. Sweeps call this automatically for every finished run when the
sweep file has an `export:` folder (see bsg.sweep). A failing plot is reported and skipped; the
copied files are always complete.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

FILES = ["config.yaml", "done.json", "metrics.csv", "reference.json", "train_log.csv",
         "per_position.npz", "unigram_stage.npz", "process.json", "extras.json"]


def export_run(run: str | Path, dest: str | Path) -> list[Path]:
    """Copy and plot one run; returns the files written to dest."""
    from .plot import plot_curves, plot_layers  # matplotlib only when needed

    run, dest = Path(run), Path(dest)
    if not (run / "done.json").exists():
        raise FileNotFoundError(f"{run} is not finished (no done.json)")
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for name in FILES:
        if (run / name).exists():
            shutil.copy2(run / name, dest / name)
            written.append(dest / name)
    plots = [("curves", lambda: plot_curves(dest))]
    struct = json.load(open(run / "process.json"))["structure"] if (run / "process.json").exists() else {}
    targets = (["factors"] if struct.get("factor_dims") else []) + ["belief"]
    snaps = sorted((run / "snapshots").glob("step_*.npz")) if (run / "snapshots").is_dir() else []
    if snaps:  # only targets that were snapshotted (bsg.analysis skips those over max_snapshot_dim, e.g. 243-dim beliefs)
        with np.load(snaps[-1], allow_pickle=False) as sn:
            have = {k[len("true/"):] for k in sn.files if k.startswith("true/")}
        plots += [(f"layers {t}", lambda t=t: plot_layers(run, t)) for t in targets if t in have]
    for what, make in plots:
        try:
            p = Path(make())
        except Exception as exc:  # noqa: BLE001 - a plot must not stop the sweep
            print(f"  export: {what} plot failed: {exc!r}")
            continue
        if p.parent.resolve() != dest.resolve():
            shutil.copy2(p, dest / p.name)
            p = dest / p.name
        written.append(p)
    print(f"  exported {run} -> {dest} ({len(written)} files)")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("dest")
    a = ap.parse_args(argv)
    export_run(a.run, a.dest)


if __name__ == "__main__":
    main()
