"""Escape time from the factored plateau vs the plateau loss gap (docs/noise_scaling_task.md).

Analysis (Phase 4):
    python -m bsg.scaling runs/noise_scaling_adam runs/noise_scaling_sgd \
        --theory docs/noise_scaling/theory/theory_sharp.csv --out docs/noise_scaling

Fitting precision at eps = 0, per factor setting (is the plateau gap resolvable?):
    python -m bsg.scaling fitcheck runs/b5000/noise_scaling_fitcheck --out docs/noise_scaling/b5000/fitcheck

Budget planning from a pilot (Phase 2):
    python -m bsg.scaling plan runs/noise_scaling_pilot --theory docs/noise_scaling/theory/theory_sharp.csv

For each run and member (reference `factored`, gap = KL(bayes || factored)):
    t_entry      KL(factored || model) < 0.5 gap                       (summarize.transitions)
    t_onset_n95  plateau = median n95 at the final layer from t_entry up to the first rise;
                 onset = first checkpoint after t_entry with n95 >= plateau + 1 for at least
                 3 consecutive checkpoints
    t_exit90     excess loss < 0.9 gap (10% of the gap recovered)      (transitions, frac 0.9)
    t_exit50     excess loss < 0.5 gap (half recovered)                (transitions, frac 0.5)
A time that is never reached is censored at the last step: the row is kept (censored = 1) but
excluded from the fits.

Plateau entry for the n95 onset (entry_kind): "kl" if t_entry exists; otherwise "geometric":
t_entry_geo, the first checkpoint from which n95 at the final layer stays <= n_factored + 2 for 3
consecutive checkpoints (n_factored = sum over factors of (states - 1), 6 for three Mess3), i.e. the
representation has collapsed to the factored dimension even though the loss has not yet resolved
the plateau; otherwise "closest" (the checkpoint closest to `factored` in KL). entry_fallback = 1
for anything but "kl".

Convergence check: excess_over_gap_at_onset = KL(bayes || model) / gap at the onset checkpoint. A
model sitting on the factored plateau has ~1; a much larger value means the escape began while the
model was still fitting the factored solution, so the onset time reflects convergence speed rather
than the plateau escape the theories describe. Rows with a ratio > 2 get convergence_limited = 1, and
every fit is reported for all rows (subset "all") and without them (subset "clean").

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

from .labels import config_label, study_label, two_lines
from .plot import load_metrics, series
from .summarize import transitions

TIMES = ["t_entry", "t_onset_n95", "t_exit90", "t_exit50"]
GEO_SLACK = 2  # geometric entry: n95 <= n_factored + GEO_SLACK
CONV_LIMIT = 2.0  # convergence_limited if excess / gap at onset exceeds this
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


def factored_dim(structure: dict) -> int | None:
    """Dimension of the factored representation: sum over factors of (states - 1)."""
    if structure.get("type") != "product":
        return None
    return int(sum(int(d) - 1 for d in structure["factor_dims"]))


def geometric_entry(steps, n95, n_factored: int | None, slack: int = GEO_SLACK, consecutive: int = 3):
    """Index of the first checkpoint from which n95 stays <= n_factored + slack for `consecutive`
    checkpoints, or None."""
    if n_factored is None:
        return None
    ok = np.asarray(n95, float) <= n_factored + slack
    for i in range(len(ok) - consecutive + 1):
        if ok[i:i + consecutive].all():
            return i
    return None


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
    excess_s = series(rows, "kl", "", "bayes")
    done = (run / "done.json").exists()
    pj = run / "process.json"
    n_fac = factored_dim(json.load(open(pj))["structure"]) if pj.exists() else None
    out = []
    for m, r50 in sorted(tr50.items()):
        st, nv = n95[m]
        _, kr = to_ref[m]
        t_last = float(st[-1])
        entry = r50["entry"]
        g_idx = geometric_entry(st, nv, n_fac)
        t_geo = float(st[g_idx]) if g_idx is not None else float("nan")
        if np.isfinite(entry):
            e_idx, kind = int(np.searchsorted(st, entry)), "kl"
        elif g_idx is not None:  # collapsed to the factored dimension, loss plateau not resolved
            e_idx, kind = g_idx, "geometric"
        else:  # neither: use the closest approach to the factored predictor
            e_idx, kind = int(np.argmin(kr)), "closest"
        onset, plateau = onset_n95(st, nv, e_idx)
        ex_st, ex = excess_s[m]
        ratio = float("nan")
        if np.isfinite(onset) and r50["gap"] > 0:
            ratio = float(ex[int(np.searchsorted(ex_st, onset))] / r50["gap"])
        row = {
            "run": str(run), "member": m, "eps": float(cfg["process"].get("noise", 0.0)),
            "optimizer": cfg["train"]["optimizer"], "lr": float(cfg["train"]["lr"]),
            "batch_size": int(cfg["data"]["batch_size"]), "steps": int(cfg["train"]["steps"]),
            "last_step": t_last, "finished": int(done), "gap": r50["gap"],
            "stopped_early": int(bool(json.load(open(run / "done.json")).get("stopped_early"))) if done else 0,
            "t_entry": entry, "t_entry_geo": t_geo, "entry_kind": kind, "entry_fallback": int(kind != "kl"),
            "n_factored": n_fac if n_fac is not None else float("nan"), "plateau_n95": plateau,
            "excess_over_gap_at_onset": ratio, "convergence_limited": int(np.isfinite(ratio) and ratio > CONV_LIMIT),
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
            n_cens = sum(r[f"{t}_censored"] for r in rs)
            for subset in ("all", "clean"):
                use = [r for r in rs if not r[f"{t}_censored"] and r[t] > 0
                       and (subset == "all" or not r.get("convergence_limited", 0))]
                for name, (fx, fy, pred) in FITS.items():
                    xs = [_safe(fx, r) for r in use]
                    ys = [_safe(fy, r, r[t]) for r in use]
                    f = fit_slope(xs, ys, [r["eps"] for r in use], n_boot)
                    out.append({"optimizer": opt, "lr": lr, "time": t, "subset": subset, "fit": name,
                                "prediction": pred, **f, "n_censored": n_cens, "n_total": len(rs)})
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
           title="escape time vs plateau loss gap\n" + study_label(dict.fromkeys(r["run"] for r in rows)))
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
           title="final dimension vs escape modes\n" + study_label(dict.fromkeys(r["run"] for r in rows)))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------- planning
def plan(pilot_dir, theory_path, eps_grid, lrs, n_seeds: int, safety: float = 3.0, max_steps: int = 2_000_000,
         slope: float = -1.0, time_key: str = "t_onset_n95", anchor_lr: float | None = 5e-4,
         allow_convergence_limited: bool = False):
    """Extrapolate the pilot onset at the largest eps to every eps under slopes -0.5 and -1
    against dL_tok, and turn the `slope` hypothesis into a step budget per (eps, lr)
    (t assumed ∝ 1/lr). Members whose onset is convergence-limited (excess > CONV_LIMIT x gap at
    onset: the escape began before the model had fitted the factored plateau) are not used as
    anchor unless `allow_convergence_limited`; if no other member has an onset, planning stops.
    Returns (table rows, budget info)."""
    theory = load_theory(theory_path)
    runs = sorted(p.parent for p in Path(pilot_dir).rglob("metrics.csv"))
    rows = [r for run in runs for r in run_times(run)]
    if not rows:
        raise SystemExit(f"no pilot runs under {pilot_dir}")
    for r in rows:
        r.update(theory_at(theory, r["eps"]))
    e_max = max(r["eps"] for r in rows)
    usable = lambda r: allow_convergence_limited or not r.get("convergence_limited", 0)
    at_max = [r for r in rows if r["eps"] == e_max]
    anchor = [r for r in at_max if not r[f"{time_key}_censored"] and usable(r)]
    if not anchor:
        anchor = [r for r in at_max if not r["t_exit90_censored"] and usable(r)]
        time_key = "t_exit90"
    if not anchor:
        n_conv = sum(int(r.get("convergence_limited", 0)) for r in at_max)
        if n_conv:
            raise SystemExit(
                f"pilot at eps={e_max}: the only onsets ({n_conv} of {len(at_max)} members) are convergence-limited "
                f"(excess loss > {CONV_LIMIT:g} x gap at onset): the escape began before the model had fitted the "
                f"factored plateau, so the onset measures fitting speed and cannot anchor step budgets. Use a "
                f"setting/eps where the gap is well above the fitting error, or pass --allow-convergence-limited.")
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
                   if np.isclose(r["eps"], eps) and r["lr"] == lr0 and not r[f"{time_key}_censored"] and usable(r)]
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
        f0 = (cfg["process"].get("factors") or [{}])[0]
        out.append({"run": str(run), "setting": (cfg.get("sweep") or {}).get("tag") or Path(run).name,
                    "x": float(f0.get("x", float("nan"))), "alpha": float(f0.get("alpha", float("nan"))),
                    "eps": float(cfg["process"].get("noise", 0.0)), "lr": float(cfg["train"]["lr"]),
                    "gap": med("gap"), "final_excess": med("final_excess"), "last_step": med("last_step"),
                    "n": len(rs), "failed": int((Path(run) / "failed.json").exists()),
                    "t_entry": med("t_entry"), "t_entry_geo": med("t_entry_geo"),
                    "fallback": sum(r["entry_fallback"] for r in rs),
                    "plateau_n95": med("plateau_n95"), "t_onset": med("t_onset_n95"),
                    "ex_gap": med("excess_over_gap_at_onset"), "conv_lim": sum(r["convergence_limited"] for r in rs),
                    "t_exit50": med("t_exit50"), "stopped": sum(r.get("stopped_early", 0) for r in rs)})
    return out


def print_pilot_table(rows, setting: bool = False):
    """Print pilot_summary rows, one line per run (medians over members); `setting` adds the run's
    name/tag, its gap, final excess loss and last step."""
    print("pilot runs (medians over members). t_entry: within 0.5 gap of `factored` in KL; t_geo: n95 collapsed to\n"
          "the factored dimension; fallback: members without a KL entry; ex/gap: excess loss / gap at onset;\n"
          f"conv: members whose onset is convergence-limited (ex/gap > {CONV_LIMIT:g})")
    head = f"{'setting':<22} {'gap':>9} {'final ex':>9} {'steps':>7} " if setting else ""
    print(head + f"{'eps':>8} {'lr':>8} {'n':>2} {'failed':>6} {'t_entry':>9} {'t_geo':>7} {'fallback':>8} "
          f"{'plateau n95':>11} {'t_onset':>9} {'ex/gap':>7} {'conv':>4} {'t_exit50':>9} {'stopped':>7}")
    for p in rows:
        pre = (f"{p['setting']:<22} {p['gap']:>9.2e} {p['final_excess']:>9.2e} {p['last_step']:>7,.0f} "
               if setting else "")
        print(pre + f"{p['eps']:>8.4g} {p['lr']:>8.2e} {p['n']:>2} {p['failed']:>6} {p['t_entry']:>9,.0f} "
              f"{p['t_entry_geo']:>7,.0f} {p['fallback']:>8} {p['plateau_n95']:>11.1f} {p['t_onset']:>9,.0f} "
              f"{p['ex_gap']:>7.1f} {p['conv_lim']:>4} {p['t_exit50']:>9,.0f} {p['stopped']:>7}", flush=True)


def pick_lr(scan_dir, ref: str = "factored") -> tuple[float | None, list[dict]]:
    """Largest learning rate in an lr scan whose run finished without failing and whose members
    all reached the factored plateau (KL entry, or geometric entry: collapsed to the factored
    dimension). Returns (lr, rows)."""
    rows = []
    for run in sorted({p.parent for p in Path(scan_dir).rglob("config.yaml")}):
        cfg = yaml.safe_load(open(run / "config.yaml"))
        lr = float(cfg["train"]["lr"])
        failed = (run / "failed.json").exists() or not (run / "done.json").exists()
        times = [] if failed or not (run / "metrics.csv").exists() else run_times(run, ref)
        ok = bool(times) and all(t["entry_kind"] in ("kl", "geometric") and np.isfinite(t["final_excess"])
                                 for t in times)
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


def write_sweep(path: Path, base: str, name: str, table, lrs, fixed: dict, header: str,
                export: str | None = None):
    cases = [{"process.noise": float(r["eps"]), "train.lr": float(lr), "train.steps": int(r[f"steps_lr{lr:g}"])}
             for r in table for lr in lrs]
    doc = {"base": base, "name": name, **({"export": export} if export else {}), "set": fixed, "cases": cases}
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


def power_fit(steps, values, first_step: float):
    """Fit values ~ A * steps^b over steps >= first_step (log-log least squares). Returns (A, b)."""
    st, v = np.asarray(steps, float), np.asarray(values, float)
    ok = (st >= first_step) & (st > 0) & (v > 0) & np.isfinite(v)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    b, la = np.polyfit(np.log(st[ok]), np.log(v[ok]), 1)
    return float(math.exp(la)), float(b)


def fitcheck(dirs, theory_dir, out: Path, frac: float = 0.5):
    """Fitting precision at eps = 0, where the excess loss is pure fitting error. For each run
    (factor setting, named by its sweep tag): median excess over members vs step, a power-law fit
    over the last decade of steps, and, for every eps in theory_<tag>.csv, the step at which the
    fitted error would fall below frac x gap (t_resolve; extrapolated, so `extrapolation` > 1 means
    beyond the run's length). Writes fitcheck.csv, fitcheck_resolve.csv and fitcheck.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    runs = sorted({p.parent for d in dirs for p in Path(d).rglob("metrics.csv")})
    summary, resolve, curves, labels = [], [], [], []
    for run in runs:
        cfg = yaml.safe_load(open(run / "config.yaml"))
        tag = (cfg.get("sweep") or {}).get("tag") or run.name
        f0 = cfg["process"]["factors"][0]
        ex = series(load_metrics(run), "kl", "", "bayes")
        steps = ex[next(iter(ex))][0]
        med = np.median(np.stack([ex[m][1] for m in ex]), axis=0)
        last = float(steps[-1])
        A, b = power_fit(steps, med, last / 10)
        at = lambda t: float(np.interp(math.log(t), np.log(np.maximum(steps, 1)), med)) if last >= t else float("nan")
        row = {"setting": tag, "x": f0.get("x"), "alpha": f0.get("alpha"), "batch_size": int(cfg["data"]["batch_size"]),
               "lr": float(cfg["train"]["lr"]), "last_step": last, "excess_1k": at(1_000), "excess_10k": at(10_000),
               "excess_final": float(med[-1]), "fit_A": A, "fit_exponent": b, "run": str(run)}
        summary.append(row)
        curves.append((tag, steps, med, A, b, last))
        labels.append(config_label(cfg))
        th_path = Path(theory_dir) / f"theory_{tag}.csv"
        if th_path.exists() and np.isfinite(b) and b < 0:
            th = load_theory(th_path)
            for e, gap in zip(th["eps"], th["dL_tok"]):
                t_res = (frac * gap / A) ** (1 / b)
                resolve.append({"setting": tag, "eps": float(e), "gap": float(gap), "target_error": frac * gap,
                                "t_resolve": float(t_res), "extrapolation": float(t_res / last)})
    if not summary:
        raise SystemExit("no runs found")
    _write_csv(out / "fitcheck.csv", summary)
    if resolve:
        _write_csv(out / "fitcheck_resolve.csv", resolve)
    fig, axs = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4), squeeze=False)
    for ax, (tag, steps, med, A, b, last), label in zip(axs[0], curves, labels):
        ax.plot(np.maximum(steps, 0.5), med, color="#222", lw=1.5, label="fitting error (eps = 0, median)")
        if np.isfinite(b):
            tt = np.logspace(np.log10(last / 10), np.log10(last * 100), 50)
            ax.plot(tt, A * tt ** b, "--", color="#d1495b", label=f"fit ∝ t^{b:.2f}, extrapolated")
        rs = [r for r in resolve if r["setting"] == tag]
        for e, c in ((0.01, "#9ecae1"), (0.03, "#6baed6"), (0.1, "#2171b5"), (0.3, "#08306b")):
            if rs:
                g = float(np.exp(np.interp(math.log(e), np.log([r["eps"] for r in rs]), np.log([r["gap"] for r in rs]))))
                ax.axhline(frac * g, color=c, ls=":", lw=1.2, label=f"{frac:g} x gap at eps {e:g}")
        ax.set(xscale="log", yscale="log", xlabel="step", ylabel="excess loss [nats/token]", title=two_lines(label))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fitcheck.png", dpi=130)
    plt.close(fig)
    print(f"{'setting':<13} {'x':>5} {'alpha':>5} {'excess@1k':>10} {'@10k':>10} {'final':>10} {'exponent':>8}")
    for r in summary:
        print(f"{r['setting']:<13} {r['x']:>5} {r['alpha']:>5} {r['excess_1k']:>10.2e} {r['excess_10k']:>10.2e} "
              f"{r['excess_final']:>10.2e} {r['fit_exponent']:>8.2f}")
    if resolve:
        print(f"\nsteps until the fitting error is below {frac:g} x gap (power-law extrapolation; x = multiple of run length):")
        eps_show = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
        print(f"{'setting':<13} " + " ".join(f"{e:>14g}" for e in eps_show))
        for tag in dict.fromkeys(r["setting"] for r in resolve):
            rs = [r for r in resolve if r["setting"] == tag]
            le, lt = np.log([r["eps"] for r in rs]), np.log([r["t_resolve"] for r in rs])
            cells = []
            for e in eps_show:
                t = float(np.exp(np.interp(math.log(e), le, lt)))
                last = next(r["last_step"] for r in summary if r["setting"] == tag)
                cells.append(f"{t:>9.2g} ({t / last:>3.0f}x)" if t / last < 1000 else f"{t:>9.2g} (>1kx)")
            print(f"{tag:<13} " + " ".join(f"{c:>14}" for c in cells))
    print(out / "fitcheck.csv")
    return summary, resolve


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
    n_cl = sum(r.get("convergence_limited", 0) for r in rows)
    n_geo = sum(r.get("entry_kind") == "geometric" for r in rows)
    print(f"{n_geo} members with geometric plateau entry; {n_cl} onsets convergence-limited "
          f"(excess > {CONV_LIMIT:g} x gap at onset; excluded from subset 'clean')")
    print(f"{'optimizer':<6} {'lr':>8} {'time':<12} {'subset':<6} {'fit':<28} {'slope':>7}  95% CI            n  cens  prediction")
    for f in fits:
        print(f"{f['optimizer']:<6} {f['lr']:>8.2e} {f['time']:<12} {f['subset']:<6} {f['fit']:<28} {f['slope']:>7.3f}  "
              f"[{f['lo']:>6.3f}, {f['hi']:>6.3f}]  {f['n']:>3} {f['n_censored']:>4}  {f['prediction']}")
    print(out / "scaling.csv")
    return rows, fits


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "plan":
        return main_plan(argv[1:])
    if argv and argv[0] == "summary":
        ap = argparse.ArgumentParser(prog="python -m bsg.scaling summary",
                                     description="One line per run of a sweep (pilot table), saved as summary.csv.")
        ap.add_argument("dir")
        ap.add_argument("--out", required=True, help="folder for summary.csv")
        a = ap.parse_args(argv[1:])
        rows = pilot_summary(a.dir)
        if not rows:
            raise SystemExit(f"no runs under {a.dir}")
        print_pilot_table(rows, setting=True)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        _write_csv(Path(a.out) / "summary.csv", rows)
        print(Path(a.out) / "summary.csv")
        return
    if argv and argv[0] == "fitcheck":
        ap = argparse.ArgumentParser(prog="python -m bsg.scaling fitcheck",
                                     description=fitcheck.__doc__)
        ap.add_argument("dirs", nargs="+")
        ap.add_argument("--theory-dir", default="docs/noise_scaling/theory", help="folder with theory_<setting>.csv")
        ap.add_argument("--out", required=True)
        ap.add_argument("--frac", type=float, default=0.5)
        a = ap.parse_args(argv[1:])
        fitcheck(a.dirs, a.theory_dir, Path(a.out), a.frac)
        return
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
    ap.add_argument("--export", default="docs/noise_scaling/adam", help="`export:` folder written to the sweep file")
    ap.add_argument("--set", nargs="*", default=["train.n_seeds=4", "train.grad_accum=2"], metavar="KEY=VALUE")
    ap.add_argument("--anchor-lr", type=float, default=5e-4, help="pilot lr whose onset anchors the budgets")
    ap.add_argument("--allow-convergence-limited", action="store_true",
                    help="also anchor on onsets that began while the excess loss was > 2 x gap (not recommended)")
    a = ap.parse_args(argv)
    print_pilot_table(pilot_summary(a.pilot))
    table, info = plan(a.pilot, a.theory, a.eps, a.lrs, a.n_seeds, a.safety, a.max_steps, a.slope,
                       anchor_lr=a.anchor_lr, allow_convergence_limited=a.allow_convergence_limited)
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
        write_sweep(Path(a.write), a.base, a.name, table, a.lrs, fixed, hdr, a.export)
        print(a.write)


if __name__ == "__main__":
    main()
