"""Probe R^2 at the steps where the model passes a reference predictor (no model, no torch).

    python scripts/paper5_kl_crossings.py                  # every run in docs/5-factor with noise_surprise.csv
    python scripts/paper5_kl_crossings.py --docs DIR --out FILE.csv

From each run's metrics.csv (KL from each reference to the model, mean over members) it finds
  t_last_token   the step after which the model stays closer to Bayes than to `last_token`
                 (last crossing of KL(bayes||model) below KL(last_token||model), log-interpolated)
  t_factored     the same for `factored`
  t_factored_0.9 the same with a margin: KL to Bayes below 0.9 x KL to `factored` from then on
  t_unigram_esc  leaving the unigram phase: first step after the minimum of KL(unigram||model) where it
                 is 3x that minimum
and from noise_surprise.csv (scripts/paper5_noise_surprise.py) the probe R^2 of g and marg1 at these
steps (final layer and all layers concatenated, interpolated in log step between checkpoints).
Writes one row per run to docs/5-factor/kl_crossings.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.plot import load_metrics, mean_series, series  # noqa: E402


def kl(rows, ref):
    s = series(rows, "kl", "", ref)
    if not s:
        return None, None
    st, v = mean_series(s)
    return st.astype(float), v.mean(0)


def last_cross(st, a, b, margin=1.0):
    """Step after which a < margin * b for good (log-interpolated); None if never or not by the end."""
    if a is None or b is None:
        return None
    above = np.nonzero(a >= margin * b)[0]
    if not len(above) or above[-1] == len(st) - 1:
        return None
    i = above[-1]
    y0, y1 = np.log(a[i] / (margin * b[i])), np.log(a[i + 1] / (margin * b[i + 1]))
    x0, x1 = np.log(max(st[i], 1)), np.log(st[i + 1])
    return float(np.exp(x0 + (x1 - x0) * y0 / (y0 - y1)))


def unigram_escape(st, u, factor=3.0):
    if u is None:
        return None
    i = int(np.argmin(u))
    esc = np.nonzero(u[i:] > factor * u[i])[0]
    return float(st[i + esc[0]]) if len(esc) else None


def r2_at(ns_rows, target, layer, step):
    if step is None:
        return None
    d = {}
    for r in ns_rows:
        if r["target"] == target and r["layer"] == layer:
            d.setdefault(int(r["step"]), []).append(float(r["value"]))
    if not d:
        return None
    x = np.log(np.maximum(np.array(sorted(d), float), 1))
    y = np.array([np.mean(d[k]) for k in sorted(d)])
    return float(np.interp(np.log(max(step, 1)), x, y))


def run_row(run: Path, docs: Path) -> dict:
    rows = load_metrics(run)
    ns = list(csv.DictReader(open(run / "noise_surprise.csv")))
    st, B = kl(rows, "bayes")
    _, F = kl(rows, "factored")
    _, L = kl(rows, "last_token")
    _, U = kl(rows, "unigram")
    t = {"t_last_token": last_cross(st, B, L), "t_factored": last_cross(st, B, F),
         "t_factored_0.9": last_cross(st, B, F, 0.9), "t_unigram_esc": unigram_escape(st, U)}
    out = {"run": run.relative_to(docs).as_posix()}
    for name, step in t.items():
        out[name] = "" if step is None else round(step)
        for target in ("g", "marg1"):
            for layer in ("final", "concat"):
                v = r2_at(ns, target, layer, step)
                out[f"{target}_{layer}@{name[2:]}"] = "" if v is None else round(v, 3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"))
    ap.add_argument("--out", default=None, help="default: <docs>/kl_crossings.csv")
    a = ap.parse_args(argv)
    docs = Path(a.docs)
    out = Path(a.out) if a.out else docs / "kl_crossings.csv"
    table = [run_row(p.parent, docs) for p in sorted(docs.rglob("noise_surprise.csv"))
             if (p.parent / "metrics.csv").exists()]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"{r['run']:26s} LT {r['t_last_token']!s:>7} g {r['g_final@last_token']!s:>6}  "
              f"F0.9 {r['t_factored_0.9']!s:>7} g {r['g_final@factored_0.9']!s:>6}  "
              f"U {r['t_unigram_esc']!s:>6} marg1 {r['marg1_final@unigram_esc']!s:>6}/{r['marg1_concat@unigram_esc']!s:>6}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
