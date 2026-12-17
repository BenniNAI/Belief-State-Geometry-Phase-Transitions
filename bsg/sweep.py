"""Run a grid of configs, one after another.

    python -m bsg.sweep configs/sweeps/noise_plateau.yaml [--dry-run]

Sweep file:
    base: ../factored_noise.yaml      # relative to the sweep file
    name: noise_plateau               # runs go to <out_dir>/<name>/<key=value,...>
    set:                              # fixed overrides (optional)
      train.steps: 5000
    grid:                             # every combination is run
      process.noise: [0.0, 0.01, 0.05, 0.1]
      model.init_std: [0.02, 0.05]
      # keys joined by commas are tied: all of them get the same value
      "process.components.0.couplings.0.eps,process.components.1.couplings.0.eps": [0.3, 1.0]
    cases:                            # optional: explicit override sets, crossed with the grid
      - {process.noise: 0.002, train.steps: 200000}
      - {process.noise: 0.02, train.steps: 20000}
      - {_tag: sharp, process.factors.0.x: 0.05}  # optional _tag: run name instead of key=value list
                                                # optional _export: export folder name instead of _tag
    export: docs/some/folder          # optional, relative to the working directory: after each run,
                                      # copy its small files to <export>/<tag> and plot there

Finished runs (with done.json) are skipped, so an interrupted sweep can be restarted. With
`export`, every finished run (also one skipped as done) whose export folder has no done.json yet
is exported (bsg.export); --export DIR overrides the folder, --export-only exports without training.
--shard K/N runs only every N-th job starting at job K (1-based), so N sweep processes can share
one GPU without running the same job twice, e.g. --shard 1/2 and --shard 2/2 in two terminals.
--only TAG [TAG ...] runs (and exports) only the jobs with these run tags (the folder name below the
sweep's name, e.g. --only 2B 3B), e.g. to start the long cases of a sweep later.
With --keep-going, a run that fails (e.g. NaN loss) is recorded in failed.json and the sweep
continues with the next run; such runs are retried on the next invocation.
"""
from __future__ import annotations

import argparse
import itertools
import json
import traceback
from pathlib import Path

import yaml

from .config import load_config
from .export import export_run
from .train import run


_ABBREV = {"process": "", "components": "c", "factors": "f", "couplings": "cp", "model": "",
           "train": "", "data": ""}


def _short(key: str) -> str:
    """Compact but unambiguous tag for a dotted key, e.g.
    process.components.1.factors.0.x -> c_1_f_0_x,  model.init_std -> init_std."""
    return "_".join(p for p in (_ABBREV.get(x, x) for x in key.split(".")) if p)


def expand(sweep_path: str | Path, extra_overrides=None):
    """All runs of a sweep file. extra_overrides (KEY=VALUE strings) are applied to every run last."""
    sweep_path = Path(sweep_path)
    sw = yaml.safe_load(open(sweep_path))
    base = (sweep_path.parent / sw["base"]).resolve()
    name = sw.get("name", sweep_path.stem)
    fixed = list((sw.get("set") or {}).items())
    grid = sw.get("grid") or {}
    keys = list(grid)
    cases = sw.get("cases") or [{}]
    jobs = []
    for case in cases:
        case = dict(case)
        case_tag = case.pop("_tag", None)
        case_export = case.pop("_export", None)
        for combo in itertools.product(*[grid[k] for k in keys]):
            overrides = list(fixed) + list(case.items())
            for k, v in zip(keys, combo):
                overrides += [(kk.strip(), v) for kk in k.split(",")]
            parts = [str(case_tag)] if case_tag is not None else [f"{_short(k)}={v}" for k, v in case.items()]
            grid_parts = [f"{_short(k.split(',')[0].strip())}={v}" for k, v in zip(keys, combo)]
            tag = ",".join(parts + grid_parts) or "base"
            cfg = load_config(base, overrides + list(extra_overrides or []))
            cfg["name"] = f"{name}/{tag}"
            cfg["sweep"] = {"name": name, "tag_dir": tag, "params": {**case, **dict(zip(keys, combo))}}
            if case_tag is not None:
                cfg["sweep"]["tag"] = str(case_tag)
            if case_export is not None:
                cfg["sweep"]["export_dir"] = ",".join([str(case_export)] + grid_parts)
            jobs.append(cfg)
    return jobs


def export_name(cfg: dict) -> str:
    """Folder of a job below the sweep's export folder: its _export if given, else its run name."""
    return cfg["sweep"].get("export_dir", cfg["sweep"]["tag_dir"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="record failed runs and continue")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="overrides applied to every run (after the sweep's own), e.g. device=cuda:1")
    ap.add_argument("--export", default=None, metavar="DIR",
                    help="copy finished runs' small files and plots to DIR/<tag> (overrides the sweep's export:)")
    ap.add_argument("--shard", default=None, metavar="K/N", help="run only jobs K, K+N, K+2N, ... (1-based)")
    ap.add_argument("--export-only", action="store_true", help="only export finished runs, train nothing")
    ap.add_argument("--only", nargs="+", default=None, metavar="TAG", help="run only the jobs with these run tags")
    a = ap.parse_args(argv)
    jobs = expand(a.sweep, a.set)
    if a.only:
        want = a.only
        tags = [j["sweep"]["tag_dir"] for j in jobs]
        missing = [t for t in want if t not in tags]
        if missing:
            raise ValueError(f"--only: no run tagged {', '.join(missing)}; tags: {', '.join(tags)}")
        jobs = [j for j in jobs if j["sweep"]["tag_dir"] in want]
    export = a.export or (yaml.safe_load(open(a.sweep)) or {}).get("export")
    print(f"{len(jobs)} runs" + (f", exported to {export}" if export else ""))
    k, n = (int(v) for v in a.shard.split("/")) if a.shard else (1, 1)
    if not 1 <= k <= n:
        raise ValueError(f"--shard {a.shard}: need 1 <= K <= N")
    for i, cfg in enumerate(jobs):
        if i % n != k - 1:
            continue
        out = Path(cfg["out_dir"]) / cfg["name"]
        status = "done" if (out / "done.json").exists() else "todo"
        print(f"[{i + 1}/{len(jobs)}] {cfg['name']} ({status})")
        if not (a.dry_run or a.export_only or status == "done"):
            if not a.keep_going:
                run(cfg, out)
            else:
                try:
                    run(cfg, out)
                    (out / "failed.json").unlink(missing_ok=True)
                except Exception as exc:  # noqa: BLE001 - record and move on
                    out.mkdir(parents=True, exist_ok=True)
                    with open(out / "failed.json", "w") as f:
                        json.dump({"error": repr(exc), "traceback": traceback.format_exc()}, f, indent=1)
                    print(f"  FAILED: {exc!r}")
        dest = Path(export) / export_name(cfg) if export else None
        if dest is not None and not a.dry_run and (out / "done.json").exists()                 and (a.export_only or not (dest / "done.json").exists()):
            try:
                export_run(out, dest)
            except Exception as exc:  # noqa: BLE001 - never lose a finished sweep to an export error
                print(f"  export FAILED: {exc!r}")


if __name__ == "__main__":
    main()
