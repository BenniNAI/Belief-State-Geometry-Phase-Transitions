"""How far each model has moved from the factored predictor towards Bayes (no training).

    python scripts/paper5_toward_bayes.py                  # docs/5-factor/0.5 and docs/5-factor/0.02
    python scripts/paper5_toward_bayes.py runs/paper5_noise/eps0.5 ...
    python scripts/paper5_toward_bayes.py --plot docs/5-factor/toward_bayes.png   # all docs/5-factor runs
    python scripts/paper5_toward_bayes.py --plot docs/5-factor/gap/toward_bayes.png --halfway \n        docs/5-factor/escape/2B docs/5-factor/gap/b3_eps0.2 docs/5-factor/gap/b2_eps0.2 docs/5-factor/gap/b1.5_eps0.2
    python scripts/paper5_toward_bayes.py --collapse docs/5-factor/collapse.png   # fraction vs error, abs. and / gap

Write the model's next-token log-probabilities as m = f + delta, with f the factored predictor and
b = f + Delta the Bayes predictor. For small differences KL is half a squared (Fisher) distance:
    KL(f || m) = |delta|^2 / 2,   KL(b || m) = |delta - Delta|^2 / 2,   gap = KL(b || f) = |Delta|^2 / 2.
Hence the projection of delta on Delta, as a fraction of Delta, is
    fraction = (gap - (KL(b || m) - KL(f || m))) / (2 gap)
(0 = behaves like the factored predictor along that direction, 1 = has learned the full entangled
correction), and the error orthogonal to it is
    other = KL(b || m) - (1 - fraction)^2 gap.
All terms are averages over the same evaluation contexts, so the identity holds for the averages.

The fraction itself needs no approximation: from the definitions,
    fraction = sum_x (b - f)(x) (log m - log f)(x) / (2 KL(b || f)),
averaged over contexts, i.e. how far log m moves away from log f in the direction in which Bayes
moves away from f. Only reading it as a projection between 0 and 1, and `other` as a non-negative
orthogonal error, needs the small-KL regime (other error of a few times the gap at most).
A negative fraction means the model is on the far side of `factored` from Bayes. Early in training
this is real: the model sits near `unigram`, whose exact fraction is about -0.3 to -0.5 for the
5-factor family at eps 0.5. Factored filtering discards the cross-factor correlations the noise
creates, so `factored` is flatter than Bayes; part of the entangled correction continues the
sharpening from `unigram` to `factored`, and any predictor flatter than `factored` lies behind it.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [ROOT / "docs" / "5-factor" / "0.5", ROOT / "docs" / "5-factor" / "0.02"]
ALL_RUNS = [ROOT / "docs" / "5-factor" / p for p in
            ("escape/2B", "escape/1M+2B", "plateau/3M", "plateau/5M", "0.5", "0.02")]
# categorical slots 1-6 of the reference palette, fixed order
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
STEPS = [2000, 5000, 10000, 20000, 50000, 100000, 200000, 250000, 400000]


def fractions(run: Path):
    gap = json.load(open(run / "reference.json"))["factored"]["mean"]
    d = defaultdict(dict)
    with open(run / "metrics.csv") as f:
        for r in csv.DictReader(f):
            if r["metric"] == "kl" and r["target"] in ("bayes", "factored") and int(r["member"]) >= 0:
                d[(r["target"], int(r["member"]))][int(r["step"])] = float(r["value"])
    members = sorted({m for _, m in d})
    rows = []
    for s in sorted(d[("bayes", members[0])]):
        row = {"step": s}
        for m in members:
            kb, kf = d[("bayes", m)][s], d[("factored", m)][s]
            fr = (gap - (kb - kf)) / (2 * gap)
            row[m] = (fr, kb - (1 - fr) ** 2 * gap)
        rows.append(row)
    return gap, members, rows


def label(run: Path) -> str:
    """e.g. '3M+2B, eps 0.5', from the run's config.yaml."""
    import yaml
    cfg = yaml.safe_load(open(run / "config.yaml"))
    kinds = [f["type"] for f in cfg["process"]["factors"]]
    parts = [f"{kinds.count(k)}{c}" for k, c in (("mess3", "M"), ("bloch_walk", "B")) if kinds.count(k)]
    betas = sorted({f.get("beta", 3.0) for f in cfg["process"]["factors"] if f["type"] == "bloch_walk"})
    beta = f", beta {'/'.join(f'{b:g}' for b in betas)}" if betas and betas != [3.0] else ""
    return f"{'+'.join(parts)}{beta}, eps {cfg['process'].get('noise', 0)}"


def plot(runs: list[Path], path: Path, reliable: float = 5.0, other_mark: float | None = 2.75e-4,
         halfway: bool = False) -> None:
    """Fraction and orthogonal error vs step, mean of seeds (band: seed range). The fraction is
    drawn bold only where the orthogonal error is below `reliable` x gap (small-KL regime).
    A dot marks where the orthogonal error falls below `other_mark` for good (hollow where the
    fraction there is not reliable); the right panel shows that level as a grey line.
    With halfway=True the dot marks instead where the fraction first passes 0.5, and the legend
    adds each run's gap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for i, run in enumerate(runs):
        gap, members, rows = fractions(run)
        c, name = COLORS[i % len(COLORS)], label(run)
        if halfway:
            name += f" (gap {gap:.1e})"
        st = np.array([r["step"] for r in rows], float)
        fr = np.array([[r[m][0] for m in members] for r in rows])
        ot = np.array([[r[m][1] for m in members] for r in rows])
        fm, om = fr.mean(1), ot.mean(1)
        ok = om < reliable * gap
        a1.plot(st, fm, color=c, lw=0.9, alpha=0.45)
        a1.plot(st, np.where(ok, fm, np.nan), color=c, lw=2, label=name)
        j = None
        if halfway and (fm > 0.5).any():
            j = int(np.argmax(fm > 0.5))
        elif not halfway and other_mark is not None and om[-1] < other_mark:
            above = np.nonzero(om >= other_mark)[0]
            j = above[-1] + 1 if len(above) else 0
        if j is not None:
            a1.plot(st[j], fm[j], "o", ms=8, mec=c, mew=2, mfc=c if ok[j] else "white", zorder=5)
            a2.plot(st[j], om[j], "o", ms=8, mec=c, mew=2, mfc=c if ok[j] else "white", zorder=5)
        a2.fill_between(st, np.clip(ot.min(1), 1e-7, None), np.clip(ot.max(1), 1e-7, None),
                        color=c, alpha=0.15, lw=0)
        a2.plot(st, np.clip(om, 1e-7, None), color=c, lw=2)
        a2.axhline(gap, color=c, lw=1, ls="--")
    a1.set(xscale="log", ylim=(-0.5, 1.05), xlim=(100, None), xlabel="step",
           ylabel="fraction towards Bayes  (0 = factored, 1 = Bayes)",
           title=f"Fraction towards Bayes (bold where other error < {reliable:g} x gap)\n"
                 + ("dot: fraction first passes 0.5 (hollow: fraction not reliable)" if halfway else
                    f"dot: other error falls below {other_mark:.2e} for good (hollow: fraction not reliable)"))
    if other_mark is not None and not halfway:
        a2.axhline(other_mark, color="#666666", lw=1.2, ls=":")
        a2.annotate(f"{other_mark:.2e}", (0, other_mark), xycoords=("axes fraction", "data"),
                    xytext=(3, 3), textcoords="offset points", ha="left", fontsize=8, color="#333333")
    a1.axhline(0, color="#999999", lw=0.8); a1.axhline(1, color="#999999", lw=0.8)
    a2.set(xscale="log", yscale="log", xlabel="step", ylabel="other (orthogonal) error, nats/token",
           title="Other error; dashed: each run's factored gap")
    for a in (a1, a2):
        a.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 3), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04 + 0.04 * ((len(l) + 2) // 3), 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(path)


COLLAPSE_RUNS = [ROOT / "docs" / "5-factor" / p for p in
                 ("escape/2B", "beta_eps0.5/b2.5", "beta_eps0.5/b2", "beta_eps0.5/b1.5", "beta_eps0.5/b1.25",
                  "gap/b3_eps0.2", "gap/b2_eps0.2", "gap/b1.5_eps0.2", "escape/1M+2B", "0.5")]
# one sequential ramp per process family (same factors and eps), dark = small gap
RAMPS = [["#0b4f9c", "#257de0", "#6aa9ec", "#a9cdf5", "#cfe2f8"],
         ["#9a3412", "#f47230", "#fbb68a", "#fdd9c0"],
         ["#555555"], ["#000000"], ["#008a17"], ["#ee7fac"]]


def collapse(runs: list[Path], path: Path, reliable: float = 5.0) -> None:
    """Fraction against the orthogonal error, absolute (left) and divided by the run's gap (right),
    mean of seeds; training runs from left to right. If the move towards Bayes starts at a fixed
    error the curves coincide on the left, if at a multiple of the gap on the right. Grey: other
    error above `reliable` x gap, where the fraction is exact but not a clean projection."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    data, fams = [], {}
    for run in runs:
        gap, members, rows = fractions(run)
        fam = re.sub(r", beta [^,]+", "", label(run))  # same factors and eps, any beta
        data.append((run, gap, fam, np.array([[r[m][0] for m in members] for r in rows]).mean(1),
                     np.array([[r[m][1] for m in members] for r in rows]).mean(1)))
        fams.setdefault(fam, []).append(gap)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for run, gap, fam, fr, ot in data:
        ramp = RAMPS[list(fams).index(fam) % len(RAMPS)]
        c = ramp[min(sorted(fams[fam]).index(gap), len(ramp) - 1)]
        a1.plot(ot, fr, color=c, lw=1.8, label=f"{label(run)} (gap {gap:.1e})")
        a2.plot(ot / gap, fr, color=c, lw=1.8)
    a2.axvspan(reliable, 1e5, color="#eeeeee", zorder=0, lw=0)
    for a in (a1, a2):
        a.set_xscale("log")
        a.invert_xaxis()
        a.axhline(0.5, color="#999999", lw=0.8)
        a.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    a1.set(xlabel="other (orthogonal) error, nats/token  (training runs left to right)",
           ylabel="fraction towards Bayes  (0 = factored, 1 = Bayes)", ylim=(-0.5, 1.05),
           title="against the absolute error")
    a2.set(xlabel="other error / gap", xlim=(1e4, None),
           title=f"against the error relative to each run's gap (grey: > {reliable:g} x gap)")
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories (default: docs/5-factor/0.5 and 0.02)")
    ap.add_argument("--all", action="store_true", help="print every checkpoint, not just ~2k, 5k, 10k, ...")
    ap.add_argument("--plot", type=Path, default=None,
                    help="save fraction and other error vs step to this PNG (default runs: all in docs/5-factor)")
    ap.add_argument("--collapse", type=Path, default=None,
                    help="save fraction vs absolute and relative orthogonal error to this PNG "
                         "(default runs: the 2B, 1M+2B and 3M+2B runs with a reliable halfway point)")
    ap.add_argument("--halfway", action="store_true",
                    help="with --plot: dot where the fraction first passes 0.5, gaps in the legend")
    a = ap.parse_args(argv)
    if a.collapse:
        collapse(a.runs or COLLAPSE_RUNS, a.collapse)
        return
    if a.plot:
        plot(a.runs or ALL_RUNS, a.plot, halfway=a.halfway)
        return
    for run in a.runs or DEFAULT_RUNS:
        gap, members, rows = fractions(run)
        print(f"===== {run}  (gap {gap:.3e} nats/token)")
        print("     step  " + "  ".join(f"fraction[{m}]  other[{m}] " for m in members))
        steps = [r["step"] for r in rows]
        pick = rows if a.all else []
        if not a.all:
            for s in STEPS:
                j = min(range(len(steps)), key=lambda i: abs(steps[i] - s))
                if abs(steps[j] - s) <= 0.2 * s and rows[j] not in pick:
                    pick.append(rows[j])
        for r in pick:
            print(f"  {r['step']:>7}  " + "  ".join(f"{r[m][0]:>10.2f}  {r[m][1]:>10.2e}" for m in members))


if __name__ == "__main__":
    main()
