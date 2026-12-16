"""Does the loss stop at the `last_token` predictor's loss? Plateaus of KL(bayes || model) by slope. (no torch)

    python scripts/paper5_last_token_plateau.py                 # every run in docs/5-factor
    python scripts/paper5_last_token_plateau.py --window 0.1 --slope 0.15

From each run's metrics.csv (mean over seeds) and reference.json: the local slope of
log10 KL(bayes || model) against log10 step, from a straight-line fit over +-window decades around
each logged step. A plateau is a stretch of at least --min-length decades where |slope| < --slope;
its level is its median KL relative to KL(bayes || last_token) (the loss of the `last_token`
predictor) and to KL(bayes || unigram). Also per run: the dip depth (minimum of KL(last_token ||
model) / KL(bayes || last_token), if the curve rises again by > 15% after it) and the slope where
KL(bayes || model) first falls below KL(bayes || last_token).

Output (--out, default docs/5-factor/last_token_plateaus.csv): one row per plateau (run, dip depth,
crossing step and slope, plateau start, end, length in decades, level / last_token, level / unigram);
runs without a plateau get one row with empty plateau columns.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "5-factor"
FIELDS = ["run", "dip_depth", "cross_step", "cross_slope", "start", "end", "decades", "level_last_token",
          "level_unigram"]


def ref(folder: Path, key: str) -> float:
    v = json.load(open(folder / "reference.json"))[key]
    return v["mean"] if isinstance(v, dict) else v


def curves(folder: Path):
    m = {}
    for r in csv.DictReader(open(folder / "metrics.csv")):
        if r["metric"] == "kl" and r["target"] in ("last_token", "bayes"):
            m.setdefault(r["target"], {}).setdefault(int(r["step"]), []).append(float(r["value"]))
    if "last_token" not in m or "bayes" not in m:
        return None
    s = np.array([k for k in sorted(m["bayes"]) if k >= 1])
    return s, np.array([np.mean(m["bayes"][k]) for k in s]), np.array([np.mean(m["last_token"][k]) for k in s])


def analyse(folder: Path, window: float, thr: float, min_len: float) -> list[dict]:
    got = curves(folder)
    if got is None:
        return []
    s, B, Lt = got
    klt, ku = ref(folder, "last_token"), ref(folder, "unigram")
    x, y = np.log10(s), np.log10(B)
    i = int(np.argmin(Lt))
    dip = Lt[i] / klt if Lt[-1] > 1.15 * Lt[i] else None
    slope = np.full(len(x), np.nan)
    for j in range(len(x)):
        sel = np.abs(x - x[j]) <= window
        if sel.sum() >= 3 and np.ptp(x[sel]) > window:
            slope[j] = np.polyfit(x[sel], y[sel], 1)[0]
    below = np.nonzero(B <= klt)[0]
    cross = dict(cross_step=int(s[below[0]]) if len(below) else None,
                 cross_slope=float(slope[below[0]]) if len(below) else None)
    base = dict(run=str(folder.relative_to(DOCS)).replace("\\", "/") if folder.is_relative_to(DOCS) else folder.name,
                dip_depth=dip, **cross)
    flat = np.abs(slope) < thr
    out, j = [], 0
    while j < len(x):
        if flat[j]:
            k = j
            while k + 1 < len(x) and flat[k + 1]:
                k += 1
            if x[k] - x[j] >= min_len:
                lev = 10 ** np.median(y[j:k + 1])
                out.append(dict(base, start=int(s[j]), end=int(s[k]), decades=float(x[k] - x[j]),
                                level_last_token=float(lev / klt), level_unigram=float(lev / ku)))
            j = k + 1
        else:
            j += 1
    return out or [base]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="exported run folders (default: every one under --docs)")
    ap.add_argument("--docs", default=str(DOCS))
    ap.add_argument("--out", default=str(DOCS / "last_token_plateaus.csv"))
    ap.add_argument("--window", type=float, default=0.1, help="half-width of the slope fit, decades")
    ap.add_argument("--slope", type=float, default=0.3, help="plateau: |slope| below this")
    ap.add_argument("--min-length", type=float, default=0.15, help="plateau: at least this many decades")
    a = ap.parse_args(argv)
    folders = [Path(p).resolve() for p in a.runs] or sorted(
        p.parent for p in Path(a.docs).rglob("metrics.csv") if (p.parent / "reference.json").exists())
    rows = [r for f in folders for r in analyse(f, a.window, a.slope, a.min_length)]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        pl = (f"{r['start']}-{r['end']} ({r['decades']:.2f} dec, {r['level_last_token']:.2g}x last_token, "
              f"{r['level_unigram']:.2g}x unigram)") if "start" in r else "no plateau"
        dd = "-" if r["dip_depth"] is None else f"{r['dip_depth']:.2f}"
        cs = "-" if r["cross_slope"] is None else f"{r['cross_slope']:+.2f}"
        print(f"{r['run']:22s} dip {dd:>5s} cross slope {cs:>6s}  {pl}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
