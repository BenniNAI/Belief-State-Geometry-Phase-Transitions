"""How far each model has moved from the factored predictor towards Bayes (no training).

    python scripts/paper5_toward_bayes.py                  # docs/5-factor/0.5 and docs/5-factor/0.02
    python scripts/paper5_toward_bayes.py runs/paper5_noise/eps0.5 ...

Write the model's next-token log-probabilities as m = f + delta, with f the factored predictor and
b = f + Delta the Bayes predictor. For small differences KL is half a squared (Fisher) distance:
    KL(f || m) = |delta|^2 / 2,   KL(b || m) = |delta - Delta|^2 / 2,   gap = KL(b || f) = |Delta|^2 / 2.
Hence the projection of delta on Delta, as a fraction of Delta, is
    fraction = (gap - (KL(b || m) - KL(f || m))) / (2 gap)
(0 = behaves like the factored predictor along that direction, 1 = has learned the full entangled
correction), and the error orthogonal to it is
    other = KL(b || m) - (1 - fraction)^2 gap.
All terms are averages over the same evaluation contexts, so the identity holds for the averages.
The approximation needs KLs much smaller than 1; early checkpoints (KL ~ 1e-2) are only rough, and
negative fractions there mean the model's errors point away from Bayes relative to `factored`.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [ROOT / "docs" / "5-factor" / "0.5", ROOT / "docs" / "5-factor" / "0.02"]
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories (default: docs/5-factor/0.5 and 0.02)")
    ap.add_argument("--all", action="store_true", help="print every checkpoint, not just ~2k, 5k, 10k, ...")
    a = ap.parse_args(argv)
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
