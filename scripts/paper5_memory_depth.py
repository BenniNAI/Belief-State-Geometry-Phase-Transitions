"""How many recent tokens does each part of the step from `factored` to Bayes need? (No training.)

    python scripts/paper5_memory_depth.py                 # eps 0.5 0.2 0.02 -> docs/5-factor/memory_depth.*
    python scripts/paper5_memory_depth.py 0.5 --n 500 --t 40
    python scripts/paper5_memory_depth.py --plot-only

The factored predictor (bsg.beliefs, `factored`) is a Boyen-Koller filter: it updates the product of
its factor beliefs exactly on each token, then keeps only the factor marginals. Its update on the
current token already uses all factors (e.g. how likely the token was noise), so its marginals are
exact for one step; it loses the correlations between factors left by earlier tokens.

Window k: start from the factored belief k tokens before position t and update the joint belief
exactly on the last k tokens (k = 0: factored; k = t: Bayes). Each window's step from `factored` is
split into the parts of scripts/paper5_fisher_split.py (first order, one per pair type), and each
part is projected onto the exact part in the Fisher metric at f: 1 = all of that part comes from the
last k tokens. By construction the first-order part is 0 at k = 1.

Process: 3 Mess3 + 2 Bloch Walks (beta 3) behind the Eq. 33 channel, as scripts/paper5_loglinear.py.
Output: memory_depth.csv (eps, t, window, part, recovery, size) and memory_depth.png.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paper5_loglinear as L  # noqa: E402
from bsg.labels import process_label, two_lines  # noqa: E402
from paper5_fisher_split import COLORS, LABELS, inner, parts  # noqa: E402

OUT = ROOT / "docs" / "5-factor"
HMM = [True] * 3 + [False] * 2
FIELDS = ["eps", "t", "window", "part", "recovery", "size"]


def run(eps: float, n: int, t: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    fs = L.factors()
    E = [L.emis(f) for f in fs]
    a, b = 1.0 - eps - eps / (L.V - 1), eps / (L.V - 1)

    def norm(e):
        return e / e.reshape(len(e), -1).sum(1).reshape(-1, 1, 1, 1, 1, 1)

    def product(e):
        m = [e.sum(axis=tuple(j for j in range(1, 6) if j != i + 1)) for i in range(5)]
        return np.einsum("na,nb,nc,nd,ne->nabcde", *m)

    def table(e):
        return np.einsum("nabcde,dD,eE->nabcDE", e, E[3], E[4]).reshape(len(e), L.V)

    def predict(Q):
        return L.predict(Q, E, a, b)

    eta = np.broadcast_to(np.einsum("a,b,c,d,e->abcde", *[f.eta0 for f in fs]), (n, 3, 3, 3, 3, 3)).copy()
    fact, zs = [eta.copy()], []
    for _ in range(t):
        p = predict(table(eta))
        p = p / p.sum(1, keepdims=True)
        x = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
        z = [x % 3, x // 3 % 3, x // 9 % 3, x // 27 % 4, x // 108 % 4]
        zs.append(z)
        eta = norm(L.step(eta, z, fs, a, b))
        fact.append(product(norm(L.step(fact[-1], z, fs, a, b))))

    f = predict(table(fact[t]))
    exact = parts(table(eta), f, predict(table(eta)), L.SHAPE, HMM, predict)
    size = {m: 0.5 * inner(f, u, u) for m, u in exact.items()}
    rows = []
    for k in sorted({0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, t} - {w for w in range(t + 1, 999)}):
        e = fact[t - k].copy()
        for s in range(t - k, t):
            e = norm(L.step(e, zs[s], fs, a, b))
        G = table(e)
        Pk = parts(G, f, predict(G), L.SHAPE, HMM, predict)
        for m, u in exact.items():
            rows.append({"eps": eps, "t": t, "window": k, "part": m,
                         "recovery": inner(f, Pk[m], u) / inner(f, u, u), "size": size[m] / size["bayes"]})
        print(f"eps {eps} window {k:>3}: " + ", ".join(
            f"{m} {r['recovery']:.3f}" for m, r in zip(exact, rows[-len(exact):])), flush=True)
    return rows


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps_list = sorted({r["eps"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(1, len(eps_list), figsize=(4.2 * len(eps_list), 3.9), sharey=True, squeeze=False)
    for ax, eps in zip(axes[0], eps_list):
        sub = [r for r in rows if r["eps"] == eps]
        for m in ["bayes", "first order", "ghmm-ghmm", "ghmm-hmm", "hmm-hmm"]:
            pts = sorted((r["window"], r["recovery"], r["size"]) for r in sub if r["part"] == m)
            if not pts:
                continue
            k, rec, sz = zip(*pts)
            lab = "whole step" if m == "bayes" else f"{LABELS[m]} ({100 * sz[0]:.0f}%)"
            ax.plot(k, rec, marker="o", ms=3, color=COLORS.get(m, "#222222"), lw=2.2 if m == "bayes" else 1.4,
                    ls="--" if m == "bayes" else "-", label=lab)
        ax.axhline(1, color="#bbbbbb", lw=0.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, max(r["window"] for r in sub))
        ax.set_xlabel("exact update on the last k tokens")
        ax.set_title(f"{two_lines(process_label({**L.PROCESS, 'noise': eps}))}, position t = {sub[0]['t']}", fontsize=9)
        ax.legend(fontsize=7, loc="lower right", title="part (share of gap)", title_fontsize=7)
    axes[0][0].set_ylabel("share of the exact part recovered")
    fig.suptitle("Pair parts come mostly from the last token; the corrected marginals only from earlier ones (more at small ε)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eps", nargs="*", type=float, default=[0.5, 0.2, 0.02])
    ap.add_argument("--n", type=int, default=300, help="sequences")
    ap.add_argument("--t", type=int, default=40, help="position at which the parts are measured")
    ap.add_argument("--out", type=Path, default=OUT, help="folder for memory_depth.csv/.png")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)
    csv_path = args.out / "memory_depth.csv"
    if args.plot_only:
        with open(csv_path) as fh:
            rows = [{k: (float(v) if k in ("eps", "recovery", "size") else v if k == "part" else int(v))
                     for k, v in r.items()} for r in csv.DictReader(fh)]
    else:
        rows = [r for eps in args.eps for r in run(eps, args.n, args.t)]
        args.out.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    plot(rows, args.out / "memory_depth.png")
    print(f"wrote {csv_path} and memory_depth.png")


if __name__ == "__main__":
    main()
