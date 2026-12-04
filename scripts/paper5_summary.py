"""Key numbers of finished paper5_noise runs, read from their metrics.csv (no training).

    python scripts/paper5_summary.py                       # docs/5-factor/0.5 and docs/5-factor/0.02
    python scripts/paper5_summary.py runs/paper5_noise/eps0.5 runs/paper5_noise/eps0.02

Per run and seed:
  - final KL(bayes || model) and KL(factored || model), and the step from which KL to bayes
    stays below KL to factored (the model is closer to Bayes than to the factored predictor)
  - both KLs and n95 at the final layer at checkpoints near 1k, 2k, 5k, ..., 400k
  - the lowest final-layer n95 after step 1000 and the final n95
  - final probe R^2 for `factors` and `belief`, all layers concatenated and final layer
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = [ROOT / "docs" / "5-factor" / "0.5", ROOT / "docs" / "5-factor" / "0.02"]
STEPS = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 250000, 400000]


def load(run: Path) -> dict:
    """(metric, layer, target, member) -> {step: value}"""
    d = defaultdict(dict)
    with open(run / "metrics.csv") as f:
        for r in csv.DictReader(f):
            d[(r["metric"], r["layer"], r["target"], int(r["member"]))][int(r["step"])] = float(r["value"])
    return d


def final_layer(d: dict) -> str:
    return str(max(int(k[1]) for k in d if k[0] == "n95" and k[1].isdigit()))


def summarize(run: Path) -> None:
    d = load(run)
    fl = final_layer(d)
    members = sorted({k[3] for k in d if k[0] == "kl" and k[3] >= 0})
    print(f"===== {run}")
    for m in members:
        kb, kf = d[("kl", "", "bayes", m)], d[("kl", "", "factored", m)]
        st = np.array(sorted(kb))
        b = np.array([kb[s] for s in st])
        fa = np.array([kf[s] for s in st])
        not_closer = np.nonzero(b >= fa)[0]
        if not len(not_closer):
            stays = int(st[0])
        elif not_closer[-1] + 1 < len(st):
            stays = int(st[not_closer[-1] + 1])
        else:
            stays = None
        n95 = d[("n95", fl, "", m)]
        ns = np.array(sorted(n95))
        nv = np.array([n95[s] for s in ns])
        late = ns > 1000
        print(f" member {m}: final KL bayes {b[-1]:.3e}, factored {fa[-1]:.3e}; "
              f"bayes closer for good from step {stays}")
        for s in STEPS:
            j = int(np.searchsorted(st, s))
            if j < len(st) and st[j] <= 1.2 * s:
                print(f"   ~{st[j]:>7}: KL_bayes {b[j]:.2e}  KL_factored {fa[j]:.2e}  "
                      f"n95(layer {fl}) {n95.get(int(st[j]), float('nan')):.0f}")
        if late.any():
            i = int(np.argmin(np.where(late, nv, np.inf)))
            print(f"   n95 (layer {fl}): min after step 1000 {nv[i]:.0f} at step {ns[i]}; final {nv[-1]:.0f}")
        for tgt in ("factors", "belief"):
            rc, rl = d[("r2", "concat", tgt, m)], d[("r2", fl, tgt, m)]
            if rc:
                last = max(rc)
                print(f"   R^2 {tgt}: concat final {rc[last]:.3f} (max {max(rc.values()):.3f}), "
                      f"layer {fl} final {rl[last]:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories (default: docs/5-factor/0.5 and 0.02)")
    a = ap.parse_args(argv)
    for run in a.runs or DEFAULT_RUNS:
        summarize(run)


if __name__ == "__main__":
    main()
