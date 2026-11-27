"""Escape time from the factored plateau vs the plateau loss gap (docs/noise_scaling_task.md).

Analysis (Phase 4):
    python -m bsg.scaling runs/noise_scaling_adam runs/noise_scaling_sgd \
        --theory docs/noise_scaling/theory_sharp.csv --out docs/noise_scaling

Budget planning from a pilot (Phase 2):
    python -m bsg.scaling plan runs/noise_scaling_pilot --theory docs/noise_scaling/theory_sharp.csv

For each run and member (reference `factored`, gap = KL(bayes || factored)):
    t_entry      KL(factored || model) < 0.5 gap                       (summarize.transitions)
    t_onset_n95  plateau = median n95 at the final layer from t_entry up to the first rise;
                 onset = first checkpoint after t_entry with n95 >= plateau + 1 for at least
                 3 consecutive checkpoints
    t_exit90     excess loss < 0.9 gap (10% of the gap recovered)      (transitions, frac 0.9)
    t_exit50     excess loss < 0.5 gap (half recovered)                (transitions, frac 0.5)
A time that is never reached is censored at the last step: the row is kept (censored = 1) but
excluded from the fits. If t_entry is never reached, t_onset_n95 uses the checkpoint where
KL(factored || model) is smallest before the rise as a fallback entry (entry_fallback = 1).

Fits (separately per optimizer, lr and time definition), with 95% bootstrap CIs from resampling
members within each eps:
    ln t       vs ln dL_tok      mode learning ~ -0.5, free energy ~ -1 (or a bit steeper)
    ln t       vs ln s_1         mode learning ~ -1
    ln(n/ln n) vs ln dL_seq      free energy ~ -1, with n = t * batch_size sequences seen
    ln t       vs ln eps         for comparison with Shai et al. (2026) Fig. 4b
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .plot import load_metrics, series
from .summarize import transitions

TIMES = ["t_entry", "t_onset_n95", "t_exit90", "t_exit50"]
FIT_TIMES = ["t_onset_n95", "t_exit90", "t_exit50"]
THEORY_COLS = ["dL_tok", "dL_seq", "s1", "s1_top", "n_top", "n_modes95", "pr"]


# ---------------------------------------------------------------------------- times per run
def onset_n95(steps, n95, entry_idx: int, rise: float = 1.0, consecutive: int = 3,
              min_plateau: int = 3):
    """(onset step, plateau level) or (nan, plateau) if n95 never rises. The plateau level at a
    candidate index i is the median of n95 over [entry_idx, i)."""
    steps, n95 = np.asarray(steps), np.asarray(n95, float)
    plateau = float(np.median(n95[entry_idx:])) if entry_idx < len(n95) else float("nan")
    for i in range(entry_idx + min_plateau, len(n95) - consecutive + 1):
        lvl = float(np.median(n95[entry_idx:i]))
        if np.all(n95[i:i + consecutive] >= lvl + rise):
            return float(steps[i]), lvl
    return float("nan"), plateau


def run_times(run: Path, ref: str = "factored") -> list[dict]:
    run = Path(run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    tr50 = {r["member"]: r for r in transitions(run, ref, 0.5)}
    if not tr50:
        return []
    tr90 = {r["member"]: r for r in transitions(run, ref, 0.9)}
    rows = load_metrics(run)
    final_layer = str(int(cfg["model"]["n_layers"]))
    n95 = series(rows, "n95", final_layer, "")
    to_ref = series(rows, "kl", "", ref)
    done = (run / "done.json").exists()
    out = []
    for m, r50 in sorted(tr50.items()):
        st, nv = n95[m]
        _, kr = to_ref[m]
        t_last = float(st[-1])
        entry = r50["entry"]
        fallback = 0
        if np.isfinite(entry):
            e_idx = int(np.searchsorted(st, entry))
        else:  # never within 0.5 gap of the factored predictor: use its closest approach
            e_idx = int(np.argmin(kr))
            fallback = 1
        onset, plateau = onset_n95(st, nv, e_idx)
        row = {
            "run": str(run), "member": m, "eps": float(cfg["process"].get("noise", 0.0)),
            "optimizer": cfg["train"]["optimizer"], "lr": float(cfg["train"]["lr"]),
            "batch_size": int(cfg["data"]["batch_size"]), "steps": int(cfg["train"]["steps"]),
            "last_step": t_last, "finished": int(done), "gap": r50["gap"],
            "stopped_early": int(bool(json.load(open(run / "done.json")).get("stopped_early"))) if done else 0,
            "t_entry": entry, "entry_fallback": fallback, "plateau_n95": plateau,
            "t_onset_n95": onset, "t_exit90": tr90[m]["exit"], "t_exit50": r50["exit"],
            "final_n95": float(nv[-1]), "final_excess": r50["final_excess"],
            "min_kl_to_ref": float(kr.min()),
        }
        for t in TIMES:
            row[f"{t}_censored"] = int(not np.isfinite(row[t]))
        row["censored"] = row["t_onset_n95_censored"]
        out.append(row)
    return out


# ---------------------------------------------------------------------------- theory join
def load_theory(path) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    rows = [r for r in rows if r["eps"] > 0 and r["dL_tok"] > 0]
    rows.sort(key=lambda r: r["eps"])
    return {k: np.array([r.get(k, np.nan) for r in rows]) for k in rows[0]}


def theory_at(theory: dict, eps: float) -> dict:
    """Theory columns at eps: exact match if on the grid, else log-log interpolation."""
    e = theory["eps"]
    out = {}
    for k in THEORY_COLS:
        if k not in theory:
            continue
        y = theory[k]
        j = np.nonzero(np.isclose(e, eps, rtol=1e-9, atol=0))[0]
        if len(j):
            out[k] = float(y[j[0]])
        elif e[0] <= eps <= e[-1] and np.all(y > 0):
            out[k] = float(np.exp(np.interp(np.log(eps), np.log(e), np.log(y))))
        else:
            out[k] = float("nan")
    return out


# ---------------------------------------------------------------------------- fits
def _ols_slope(x, y):
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan"), float("nan")
    p = np.polyfit(x, y, 1)
    return float(p[0]), float(p[1])


def fit_slope(x, y, groups, n_boot: int = 2000, seed: int = 0):
    """OLS slope of y on x with a percentile bootstrap CI, resampling points within each group
    (eps value), so every eps stays in each replicate."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, groups = x[ok], y[ok], groups[ok]
    slope, icpt = _ols_slope(x, y)
    res = {"slope": slope, "intercept": icpt, "n": int(len(x)), "n_groups": int(len(np.unique(groups))),
           "lo": float("nan"), "hi": float("nan")}
    if res["n_groups"] < 2:
        return res
    rng = np.random.default_rng(seed)
    idx_by = [np.nonzero(groups == g)[0] for g in np.unique(groups)]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])
        b, _ = _ols_slope(x[idx], y[idx])
        if np.isfinite(b):
            boots.append(b)
    if boots:
        res["lo"], res["hi"] = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    return res


FITS = {
    # name: (x(row), y(row, t), prediction text)
    "lnT_vs_ln_dL_tok": (lambda r: math.log(r["dL_tok"]), lambda r, t: math.log(t), "mode -0.5 | free energy -1"),
    "lnT_vs_ln_s1": (lambda r: math.log(r["s1_top"]), lambda r, t: math.log(t), "mode -1"),
    "ln_n_over_ln_n_vs_ln_dL_seq": (lambda r: math.log(r["dL_seq"]),
                                    lambda r, t: math.log(t * r["batch_size"] / math.log(t * r["batch_size"])),
                                    "free energy -1"),
    "lnT_vs_ln_eps": (lambda r: math.log(r["eps"]), lambda r, t: math.log(t), "paper Fig. 4b ~ -1.2"),
}


def _safe(f, *a):
    try:
        v = f(*a)
        return v if np.isfinite(v) else float("nan")
    except (ValueError, ZeroDivisionError, KeyError, TypeError):
        return float("nan")


def fit_all(rows, n_boot: int = 2000) -> list[dict]:
    arms = defaultdict(list)
    for r in rows:
        arms[(r["optimizer"], r["lr"])].append(r)
    out = []
    for (opt, lr), rs in sorted(arms.items()):
        for t in FIT_TIMES:
            use = [r for r in rs if not r[f"{t}_censored"] and r[t] > 0]
            n_cens = sum(r[f"{t}_censored"] for r in rs)
            for name, (fx, fy, pred) in FITS.items():
                xs = [_safe(fx, r) for r in use]
                ys = [_safe(fy, r, r[t]) for r in use]
                f = fit_slope(xs, ys, [r["eps"] for r in use], n_boot)
                out.append({"optimizer": opt, "lr": lr, "time": t, "fit": name, "prediction": pred,
                            **f, "n_censored": n_cens, "n_total": len(rs)})
    return out


# ---------------------------------------------------------------------------- plots
def _arm_colors(rows):
    arms = sorted({(r["optimizer"], r["lr"]) for r in rows})
    cmap = ["#2f6db5", "#d1495b", "#3a9a5b", "#c49a3a", "#7b4fa8", "#555555"]
    return {a: cmap[i % len(cmap)] for i, a in enumerate(arms)}


def plot_scaling(rows, out: Path, time_key: str = "t_onset_n95", lr_steps: bool = False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = _arm_colors(rows)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ymin, ymax = np.inf, 0
    for arm, c in colors.items():
        rs = [r for r in rows if (r["optimizer"], r["lr"]) == arm and np.isfinite(r.get("dL_tok", np.nan))]
        scale = (lambda r: r["lr"]) if lr_steps else (lambda r: 1.0)
        fin = [r for r in rs if not r[f"{time_key}_censored"]]
        cen = [r for r in rs if r[f"{time_key}_censored"]]
        if fin:
            y = [r[time_key] * scale(r) for r in fin]
            ax.scatter([r["dL_tok"] for r in fin], y, s=16, color=c, alpha=0.75, label=f"{arm[0]} lr {arm[1]:g}")
            ymin, ymax = min(ymin, min(y)), max(ymax, max(y))
        if cen:
            y = [r["last_step"] * scale(r) for r in cen]
            ax.scatter([r["dL_tok"] for r in cen], y, s=28, marker="^", facecolors="none", edgecolors=c,
                       label=f"{arm[0]} lr {arm[1]:g} censored (> last step)")
            ymin, ymax = min(ymin, min(y)), max(ymax, max(y))
    xs = np.array([r["dL_tok"] for r in rows if np.isfinite(r.get("dL_tok", np.nan))])
    if len(xs) and ymax > 0:
        xr = np.array([xs.min(), xs.max()])
        y0 = math.sqrt(ymin * ymax)
        xm = math.sqrt(xr[0] * xr[1])
        for k, ls in ((-0.5, "--"), (-1.0, ":")):
            ax.plot(xr, y0 * (xr / xm) ** k, ls, color="#888", lw=1.2, label=f"slope {k:g}")
    ax.set(xscale="log", yscale="log", xlabel="ΔL_tok [nats/token]",
           ylabel=f"{time_key}" + (" × lr" if lr_steps else " [steps]"),
           title="escape time vs plateau loss gap")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_final_n95(rows, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = _arm_colors(rows)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for arm, c in colors.items():
        rs = [r for r in rows if (r["optimizer"], r["lr"]) == arm]
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(rs))
        ax.scatter(np.array([r.get("n_top", np.nan) for r in rs]) + jit, [r["final_n95"] for r in rs], s=14,
                   color=c, alpha=0.7, label=f"{arm[0]} lr {arm[1]:g}")
    ax.set(xlabel="leading escape modes (theory n_top)", ylabel="final n95 (final layer)",
           title="final dimension vs escape modes")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------- planning
def plan(pilot_dir, theory_path, eps_grid, lrs, n_seeds: int, safety: float = 3.0, max_steps: int = 2_000_000,
         slope: float = -1.0, time_key: str = "t_onset_n95", anchor_lr: float | None = 5e-4):
    """Extrapolate the pilot onset at the largest eps to every eps under slopes -0.5 and -1
    against dL_tok, and turn the `slope` hypothesis into a step budget per (eps, lr)
    (t assumed ∝ 1/lr). Returns (table rows, budget info)."""
    theory = load_theory(theory_path)
    runs = sorted(p.parent for p in Path(pilot_dir).rglob("metrics.csv"))
    rows = [r for run in runs for r in run_times(run)]
    if not rows:
        raise SystemExit(f"no pilot runs under {pilot_dir}")
    for r in rows:
        r.update(theory_at(theory, r["eps"]))
    e_max = max(r["eps"] for r in rows)
    anchor = [r for r in rows if r["eps"] == e_max and not r[f"{time_key}_censored"]]
    if not anchor:
        anchor = [r for r in rows if r["eps"] == e_max and not r["t_exit90_censored"]]
        time_key = "t_exit90"
    if not anchor:
        raise SystemExit(f"pilot at eps={e_max} shows no onset: run it longer before planning")
    lrs_at = sorted({r["lr"] for r in anchor})  # anchor on a single learning rate: anchor_lr if possible
    lr0 = anchor_lr if anchor_lr in lrs_at else max(lrs_at)
    anchor = [r for r in anchor if r["lr"] == lr0]
    t0 = float(np.median([r[time_key] for r in anchor]))
    dl0 = theory_at(theory, e_max)["dL_tok"]
    sec = []
    for run in runs:
        dj = Path(run) / "done.json"
        if dj.exists():
            d = json.load(open(dj))
            cfg = yaml.safe_load(open(Path(run) / "config.yaml"))
            if "train_seconds_per_step" in d:
                sec.append((d["train_seconds_per_step"] / int(cfg["train"]["n_seeds"]),
                            d["eval_seconds"] / max(1, json.load(open(Path(run) / "meta.json"))["n_checkpoints"])))
    sps_member = float(np.median([s[0] for s in sec])) if sec else float("nan")
    eval_per_ckpt = float(np.median([s[1] for s in sec])) if sec else float("nan")
    table = []
    for eps in eps_grid:
        dl = theory_at(theory, eps)["dL_tok"]
        pilot_t = [r[time_key] for r in rows
                   if np.isclose(r["eps"], eps) and r["lr"] == lr0 and not r[f"{time_key}_censored"]]
        row = {"eps": eps, "dL_tok": dl,
               "t_pred_slope_-0.5": t0 * (dl / dl0) ** -0.5, "t_pred_slope_-1": t0 * (dl / dl0) ** -1.0,
               "pilot_t": float(np.median(pilot_t)) if pilot_t else float("nan")}
        for lr in lrs:
            need = safety * t0 * (dl / dl0) ** slope * (lr0 / lr)
            steps = int(min(max_steps, _round_steps(need)))
            row[f"steps_lr{lr:g}"] = steps
            row[f"capped_lr{lr:g}"] = int(need > max_steps)
        table.append(row)
    total_steps = sum(r[f"steps_lr{lr:g}"] for r in table for lr in lrs)
    gpu_h = total_steps * sps_member * n_seeds / 3600 if np.isfinite(sps_member) else float("nan")
    info = {"anchor_eps": e_max, "anchor_time": time_key, "anchor_t": t0, "anchor_lr": lr0, "anchor_dL": dl0,
            "train_seconds_per_step_per_member": sps_member, "eval_seconds_per_checkpoint": eval_per_ckpt,
            "total_steps": total_steps, "gpu_hours_train": gpu_h, "slope_used": slope, "safety": safety}
    return table, info


def pilot_summary(pilot_dir) -> list[dict]:
    """One line per pilot run: did it fail, reach the factored plateau, rise in n95, escape?"""
    runs = sorted({p.parent for p in Path(pilot_dir).rglob("config.yaml")})
    rows = [r for run in runs if (run / "metrics.csv").exists() for r in run_times(run)]
    out = []
    for run in runs:
        rs = [r for r in rows if r["run"] == str(run)]
        cfg = yaml.safe_load(open(Path(run) / "config.yaml"))
        med = lambda k: float(np.nanmedian([r[k] for r in rs])) if rs and any(np.isfinite(r[k]) for r in rs) else float("nan")
        out.append({"run": str(run), "eps": float(cfg["process"].get("noise", 0.0)), "lr": float(cfg["train"]["lr"]),
                    "n": len(rs), "failed": int((Path(run) / "failed.json").exists()),
                    "t_entry": med("t_entry"), "fallback": sum(r["entry_fallback"] for r in rs),
                    "plateau_n95": med("plateau_n95"), "t_onset": med("t_onset_n95"), "t_exit50": med("t_exit50"),
                    "stopped": sum(r.get("stopped_early", 0) for r in rs)})
    return out


def pick_lr(scan_dir, ref: str = "factored") -> tuple[float | None, list[dict]]:
    """Largest learning rate in an lr scan whose run finished without failing and whose members
    all came within 0.5 gap of the factored predictor (t_entry reached). Returns (lr, rows)."""
    rows = []
    for run in sorted({p.parent for p in Path(scan_dir).rglob("config.yaml")}):
        cfg = yaml.safe_load(open(run / "config.yaml"))
        lr = float(cfg["train"]["lr"])
        failed = (run / "failed.json").exists() or not (run / "done.json").exists()
        times = [] if failed or not (run / "metrics.csv").exists() else run_times(run, ref)
        ok = bool(times) and all(np.isfinite(t["t_entry"]) and np.isfinite(t["final_excess"]) for t in times)
        rows.append({"run": str(run), "lr": lr, "failed": int(failed), "reached_plateau": int(ok),
                     "t_entry_median": float(np.median([t["t_entry"] for t in times])) if times else float("nan"),
                     "t_onset_median": float(np.nanmedian([t["t_onset_n95"] for t in times]))
                     if times and any(np.isfinite(t["t_onset_n95"]) for t in times) else float("nan")})
    good = [r["lr"] for r in rows if r["reached_plateau"]]
    return (max(good) if good else None), sorted(rows, key=lambda r: r["lr"])


def _round_steps(x: float) -> int:
    """Round up to 2 significant digits."""
    if x <= 100:
        return 100
    p = 10 ** (int(math.floor(math.log10(x))) - 1)
    return int(math.ceil(x / p) * p)


def write_sweep(path: Path, base: str, name: str, table, lrs, fixed: dict, header: str):
    cases = [{"process.noise": float(r["eps"]), "train.lr": float(lr), "train.steps": int(r[f"steps_lr{lr:g}"])}
             for r in table for lr in lrs]
    doc = {"base": base, "name": name, "set": fixed, "cases": cases}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(header)
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=None)


# ---------------------------------------------------------------------------- CLI
def _write_csv(path: Path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def analyse(dirs, theory_path, out: Path, n_boot: int = 2000):
    out.mkdir(parents=True, exist_ok=True)
    theory = load_theory(theory_path)
    runs = sorted({p.parent for d in dirs for p in Path(d).rglob("metrics.csv")})
    rows = []
    for run in runs:
        for r in run_times(run):
            r.update(theory_at(theory, r["eps"]))
            rows.append(r)
    if not rows:
        raise SystemExit("no runs found")
    _write_csv(out / "scaling.csv", rows)
    fits = fit_all(rows, n_boot)
    _write_csv(out / "scaling_fits.csv", fits)
    for t in FIT_TIMES:
        plot_scaling(rows, out / f"scaling_{t}.png", t)
        plot_scaling(rows, out / f"scaling_{t}_lr_steps.png", t, lr_steps=True)
    plot_final_n95(rows, out / "final_n95_vs_modes.png")
    n_c = sum(r["censored"] for r in rows)
    print(f"{len(rows)} members from {len(runs)} runs; {n_c} censored at onset (excluded from fits)")
    print(f"{'optimizer':<6} {'lr':>8} {'time':<12} {'fit':<28} {'slope':>7}  95% CI            n  cens  prediction")
    for f in fits:
        print(f"{f['optimizer']:<6} {f['lr']:>8.2e} {f['time']:<12} {f['fit']:<28} {f['slope']:>7.3f}  "
              f"[{f['lo']:>6.3f}, {f['hi']:>6.3f}]  {f['n']:>3} {f['n_censored']:>4}  {f['prediction']}")
    print(out / "scaling.csv")
    return rows, fits


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "plan":
        return main_plan(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="sweep directories (or single runs)")
    ap.add_argument("--theory", required=True, help="theory CSV from bsg.theory")
    ap.add_argument("--out", default="docs/noise_scaling")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    analyse(a.dirs, a.theory, Path(a.out), a.n_boot)


def main_plan(argv):
    ap = argparse.ArgumentParser(prog="python -m bsg.scaling plan",
                                 description="Extrapolate pilot onsets to an eps grid and write sweep files.")
    ap.add_argument("pilot")
    ap.add_argument("--theory", required=True)
    ap.add_argument("--eps", nargs="+", type=float, required=True, help="eps grid of the main sweep")
    ap.add_argument("--lrs", nargs="+", type=float, default=[2.5e-4, 5e-4])
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--safety", type=float, default=3.0, help="steps = safety x predicted onset")
    ap.add_argument("--slope", type=float, default=-1.0, help="hypothesis used for the budget (-1 is longer)")
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--write", default=None, help="write a sweep YAML with these steps to this path")
    ap.add_argument("--base", default="../noise_scaling.yaml")
    ap.add_argument("--name", default="noise_scaling_adam")
    ap.add_argument("--set", nargs="*", default=["train.n_seeds=4", "train.grad_accum=2"], metavar="KEY=VALUE")
    ap.add_argument("--anchor-lr", type=float, default=5e-4, help="pilot lr whose onset anchors the budgets")
    a = ap.parse_args(argv)
    print("pilot runs (medians over members; fallback = members that never got within 0.5 gap of `factored`):")
    print(f"{'eps':>8} {'lr':>8} {'n':>2} {'failed':>6} {'t_entry':>9} {'fallback':>8} {'plateau n95':>11} "
          f"{'t_onset':>9} {'t_exit50':>9} {'stopped':>7}")
    for p in pilot_summary(a.pilot):
        print(f"{p['eps']:>8.4g} {p['lr']:>8.2e} {p['n']:>2} {p['failed']:>6} {p['t_entry']:>9,.0f} {p['fallback']:>8} "
              f"{p['plateau_n95']:>11.1f} {p['t_onset']:>9,.0f} {p['t_exit50']:>9,.0f} {p['stopped']:>7}", flush=True)
    table, info = plan(a.pilot, a.theory, a.eps, a.lrs, a.n_seeds, a.safety, a.max_steps, a.slope,
                       anchor_lr=a.anchor_lr)
    print(json.dumps(info, indent=1))
    print(f"{'eps':>8} {'dL_tok':>10} {'t(-0.5)':>10} {'t(-1)':>10} {'pilot':>9}  " +
          "  ".join(f"steps@lr{lr:g}" for lr in a.lrs))
    for r in table:
        cap = ["*" if r[f"capped_lr{lr:g}"] else " " for lr in a.lrs]
        print(f"{r['eps']:>8.4g} {r['dL_tok']:>10.3e} {r['t_pred_slope_-0.5']:>10,.0f} {r['t_pred_slope_-1']:>10,.0f} "
              f"{r['pilot_t']:>9,.0f}  " + "  ".join(f"{r[f'steps_lr{lr:g}']:>12,}{c}" for lr, c in zip(a.lrs, cap)))
    if any(r[f"capped_lr{lr:g}"] for r in table for lr in a.lrs):
        print("* capped at --max-steps: these runs are expected to end before onset (censored)")
    if a.write:
        from .config import parse_overrides

        fixed = dict(parse_overrides(a.set))
        hdr = (f"# Written by `python -m bsg.scaling plan` from {a.pilot}.\n"
               f"# Steps = {a.safety:g} x onset predicted with slope {a.slope:g} vs dL_tok, anchored at the\n"
               f"# pilot's eps={info['anchor_eps']:g} ({info['anchor_time']} = {info['anchor_t']:.0f} steps at lr "
               f"{info['anchor_lr']:g}), scaled by 1/lr.\n"
               f"# Estimated training time: {info['gpu_hours_train']:.1f} GPU-hours (excluding evaluation).\n")
        write_sweep(Path(a.write), a.base, a.name, table, a.lrs, fixed, hdr)
        print(a.write)


if __name__ == "__main__":
    main()
