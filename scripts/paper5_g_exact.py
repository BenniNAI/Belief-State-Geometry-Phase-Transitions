"""Model-free checks of two hypotheses about how the model uses g (numpy, CPU; no checkpoints).

    python scripts/paper5_g_exact.py                    # every noisy product run under docs/5-factor
    python scripts/paper5_g_exact.py docs/5-factor/0.5 docs/5-factor/gap/b2_eps0.2 --seqs 2000
    python scripts/paper5_g_exact.py --plot-only

Patching g (scripts/paper5_g_patch.py) left two questions, answered here from the exact filter of
each run's process (paper5_noise_surprise.Exact; sequences of the run's context length).

1. Which position: why do the eps 0.2 runs use g mostly from the token before (as g_prev), the
   eps 0.5 runs mostly at the token itself? The corrected marginals need r, how much x_t revises
   whether x_(t-1) was genuine. Exactly

       r = A B,   A = g'(1 - g'),   B = (l_A - l_N) / (g' l_A + (1 - g') l_N),

   g' = P(x_(t-1) genuine) as known at t-1 (g_prev), l_A, l_N the probabilities of x_t after the
   genuine and the noise reading of x_(t-1). Hypothesis: at eps 0.5 A varies little and r varies
   with x_t (with g at t); at low noise g' is near 1 except after a surprising token, and r varies
   with g'. Measured: how much of r's variance a function of g, of g', of both, of B gives (eta^2,
   binned, held-out; g' alone gives ~0, since r's sign comes from x_t), what each adds to the other
   (only_g = both - g', only_gprev = both - g), and how the variance of log|r| splits into log A,
   log|B| and their covariance, weighted by r^2 (rows where r is large count).

2. Pooling: does the noise judgement stop splitting into pairs of factors when there are more of
   them? logit g = log a - log b_x + log P_clean(x_t), and log P_clean is nearly the sum of the
   factors' l_j = log P_j(x_t,j) (each factor's marginal prediction of its part of the token): the
   evidence adds up, and g is its sigmoid. For factor i, compare
       star     sum over j != i of f_ij(l_i, l_j): each other factor tells i separately
       singles  sum over j of f_j(l_j): no interaction at all
       pooled   h(sum_j l_j): one scalar
   (binned, backfitted, held-out R^2), for the targets g and g(1 - g) (the weight of the covariance
   the token leaves), and the same for r with per-factor m_j = log P_j(x_t,j | genuine reading of
   x_(t-1)) - log P_j(x_t,j | noise reading), each term also binned in g'. With 2 factors star is
   the full function (up to binning); the hypothesis predicts it falls short with 5.

Results: <docs>/g_exact.csv (one line per run) and g_exact.png.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paper5_noise_surprise import MIN_T, Exact, marginals  # noqa: E402

FIELDS = ["run", "factors", "K", "eps", "rows", "mean_g", "mean_g_prev", "check_r",
          # 1. which position
          "eta2_r_g", "eta2_r_gprev", "eta2_r_both", "only_g", "only_gprev", "eta2_r_B",
          "logvar_A", "logvar_B", "logvar_cov",
          # 2. pooling
          "g_star", "g_singles", "g_pooled", "gw_star", "gw_singles", "gw_pooled",
          "r_star", "r_singles", "r_pooled"]


# ---------------------------------------------------------------------------
# Binned regression (numpy)
# ---------------------------------------------------------------------------

def edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Inner quantile edges of x (at most n_bins bins; ties merge bins)."""
    return np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))


def bin_index(cols: list[np.ndarray], cuts: list[np.ndarray]) -> np.ndarray:
    """Joint bin of several variables, as one integer per row."""
    idx = np.zeros(len(cols[0]), dtype=np.int64)
    for x, e in zip(cols, cuts):
        idx = idx * (len(e) + 1) + np.searchsorted(e, x, side="right")
    return idx


def r2(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones_like(y) if w is None else w
    m = np.average(y, weights=w)
    return float(1 - np.average((y - yhat) ** 2, weights=w) / np.average((y - m) ** 2, weights=w))


def additive_fit(y: np.ndarray, terms_tr: list[np.ndarray], terms_te: list[np.ndarray], y_te: np.ndarray,
                 iters: int = 40) -> float:
    """Backfitted sum of binned terms (each a joint bin index per row), fitted on the training rows;
    R^2 on the test rows. Empty bins predict 0 for their term."""
    mu = y.mean()
    size = [int(max(t.max(initial=0), s.max(initial=0))) + 1 for t, s in zip(terms_tr, terms_te)]
    vals = [np.zeros(n) for n in size]
    cnt = [np.bincount(t, minlength=n) for t, n in zip(terms_tr, size)]
    fit = np.zeros_like(y)
    for _ in range(iters if len(terms_tr) > 1 else 1):
        for k, t in enumerate(terms_tr):
            part = y - mu - (fit - vals[k][t])
            new = np.bincount(t, weights=part, minlength=size[k]) / np.maximum(cnt[k], 1)
            fit += new[t] - vals[k][t]
            vals[k] = new
    pred = mu + sum(v[t] for v, t in zip(vals, terms_te))
    return r2(y_te, pred)


def eta2(y, cols, n_bins, tr, te) -> float:
    """Held-out R^2 of the best function of cols (joint bins)."""
    cuts = [edges(c[tr], n_bins) for c in cols]
    return additive_fit(y[tr], [bin_index([c[tr] for c in cols], cuts)],
                        [bin_index([c[te] for c in cols], cuts)], y[te])


def compare_forms(y, z: list[np.ndarray], tr, te, extra=None, n_pair: int = 10, n_one: int = 30) -> dict:
    """star / singles / pooled R^2 (held-out) of y from per-factor scalars z_j; star and singles averaged
    over the factor i whose view they take (singles does not depend on i). extra: a variable added to
    every term (binned coarser)."""
    K = len(z)
    ex_cols = [] if extra is None else [extra]
    n2 = n_pair if extra is None else max(4, n_pair * 2 // 3)
    cut2 = [edges(c[tr], n2) for c in z]
    cut1 = [edges(c[tr], n_one if extra is None else n2) for c in z]
    cutx = [edges(c[tr], n2) for c in ex_cols]

    def idx(cols, cuts, rows):
        return bin_index([c[rows] for c in cols], cuts)

    singles_tr = [idx(ex_cols + [z[j]], cutx + [cut1[j]], tr) for j in range(K)]
    singles_te = [idx(ex_cols + [z[j]], cutx + [cut1[j]], te) for j in range(K)]
    singles = additive_fit(y[tr], singles_tr, singles_te, y[te])
    star = []
    for i in range(K):
        others = [j for j in range(K) if j != i]
        t_tr = [idx(ex_cols + [z[i], z[j]], cutx + [cut2[i], cut2[j]], tr) for j in others]
        t_te = [idx(ex_cols + [z[i], z[j]], cutx + [cut2[i], cut2[j]], te) for j in others]
        star.append(additive_fit(y[tr], t_tr, t_te, y[te]))
    s = sum(z)
    cuts = cutx + [edges(s[tr], n_one if extra is None else 2 * n2)]
    pooled = additive_fit(y[tr], [idx(ex_cols + [s], cuts, tr)], [idx(ex_cols + [s], cuts, te)], y[te])
    return {"star": float(np.mean(star)), "singles": singles, "pooled": pooled}


def log_split(A: np.ndarray, B: np.ndarray) -> dict:
    """Shares of Var(log|AB|) from log A, log|B| and 2 Cov, weighted by (AB)^2."""
    w = (A * B) ** 2
    la, lb = np.log(np.maximum(A, 1e-300)), np.log(np.maximum(np.abs(B), 1e-300))
    ma, mb = np.average(la, weights=w), np.average(lb, weights=w)
    va, vb = np.average((la - ma) ** 2, weights=w), np.average((lb - mb) ** 2, weights=w)
    cov = np.average((la - ma) * (lb - mb), weights=w)
    tot = va + vb + 2 * cov
    return {"A": float(va / tot), "B": float(vb / tot), "cov": float(2 * cov / tot)}


# ---------------------------------------------------------------------------
# Exact quantities per row
# ---------------------------------------------------------------------------

def factor_prob(ex: Exact, m: list[np.ndarray], z: list[np.ndarray]) -> list[np.ndarray]:
    """P_j(z_j | factor marginal m_j) = m_j T_j[z_j] 1 for every factor j."""
    return [np.einsum("nd,nde->n", mj, ex.T[j][zj]) for j, (mj, zj) in enumerate(zip(m, z))]


def rows(ex: Exact, tokens: np.ndarray, beliefs: np.ndarray, rng, n_rows: int) -> dict:
    """Per-row g, g', A, B, r and the per-factor evidence l_j, m_j (rows with >= MIN_T tokens seen)."""
    n, L1 = beliefs.shape[:2]
    flat = np.array([(i, t) for i in range(n) for t in range(MIN_T, L1)])
    flat = flat[rng.permutation(len(flat))[:n_rows]]
    i, t = flat[:, 0], flat[:, 1]
    eta2, eta1 = beliefs[i, t - 2], beliefs[i, t - 1]
    x_prev, x_t = tokens[i, t - 2], tokens[i, t - 1]
    g, _, _ = ex.genuine(eta1, x_t)
    gp, belA, belN = ex.genuine(eta2, x_prev)
    lA, lN = ex.likelihood(belA, x_t), ex.likelihood(belN, x_t)
    p = gp * lA + (1 - gp) * lN
    A, B = gp * (1 - gp), (lA - lN) / p
    s = gp * lA / p
    r = s - gp
    z = ex.split(x_t.copy())
    ell = [np.log(np.maximum(q, 1e-300)) for q in factor_prob(ex, marginals(ex, eta1), z)]
    pa = factor_prob(ex, marginals(ex, belA), z)
    pn = factor_prob(ex, marginals(ex, belN), z)
    m = [np.log(np.maximum(u, 1e-300)) - np.log(np.maximum(v, 1e-300)) for u, v in zip(pa, pn)]
    return dict(g=g, gp=gp, A=A, B=B, r=r, ell=ell, m=m, check_r=float(np.abs(A * B - r).max()))


def run_row(folder: Path, n_seq: int, n_rows: int, seed: int = 0) -> dict | None:
    cfg = yaml.safe_load(open(folder / "config.yaml"))
    spec = cfg["process"]
    if spec.get("type") != "product" or not float(spec.get("noise", 0) or 0):
        return None
    ex = Exact(spec)
    rng = np.random.default_rng(seed)
    tokens, beliefs = ex.sample(n_seq, int(cfg["data"]["ctx_len"]) - 1, rng)
    R = rows(ex, tokens, beliefs, rng, n_rows)
    N = len(R["g"])
    perm = rng.permutation(N)
    tr, te = perm[: N // 2], perm[N // 2:]
    g, gp, r = R["g"], R["gp"], R["r"]
    out = dict(run=folder.as_posix(), K=ex.K, eps=float(spec["noise"]), rows=N,
               factors="+".join(f.get("type", "?") if isinstance(f, dict) else str(f) for f in spec["factors"]),
               mean_g=float(g.mean()), mean_g_prev=float(gp.mean()), check_r=R["check_r"],
               eta2_r_g=eta2(r, [g], 30, tr, te), eta2_r_gprev=eta2(r, [gp], 30, tr, te),
               eta2_r_both=eta2(r, [g, gp], 20, tr, te), eta2_r_B=eta2(r, [R["B"]], 30, tr, te))
    out["only_g"] = out["eta2_r_both"] - out["eta2_r_gprev"]  # what g adds to g' (and the reverse)
    out["only_gprev"] = out["eta2_r_both"] - out["eta2_r_g"]
    out.update({f"logvar_{k}": v for k, v in log_split(R["A"], R["B"]).items()})
    for name, y in [("g", g), ("gw", g * (1 - g))]:
        out.update({f"{name}_{k}": v for k, v in compare_forms(y, R["ell"], tr, te).items()})
    out.update({f"r_{k}": v for k, v in compare_forms(r, R["m"], tr, te, extra=gp).items()})
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def plot(csv_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows_ = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2))
    labels = [r["run"] for r in rows_]
    x = np.arange(len(rows_))
    for k, c, lab in [("eta2_r_g", "#f47230", "g (at t)"), ("only_gprev", "#b5452f", "what g' (= g_prev) adds to g"),
                      ("eta2_r_both", "#333333", "both"), ("logvar_A", "#257de0", "share of Var log|r| from log A = log g'(1-g')")]:
        a.plot(x, [float(r[k]) for r in rows_], "o-" if k != "logvar_A" else "s--", color=c, label=lab, lw=1.2)
    a.set_xticks(x, [f"{l}\n(eps {float(r['eps']):g})" for l, r in zip(labels, rows_)], rotation=70, fontsize=7)
    a.set_ylim(-0.05, 1.05)
    a.set_ylabel("R² of r from a function of ... (held-out)")
    a.set_title("1. which position: what r (the revision of x_(t-1) by x_t) varies with", fontsize=9)
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
    K = np.array([int(r["K"]) for r in rows_])
    jit = (np.arange(len(rows_)) % 5 - 2) * 0.04
    for k, c, mk, lab in [("g_star", "#f47230", "o", "g: star (pairs with factor i)"),
                          ("g_singles", "#f47230", "x", "g: singles"),
                          ("gw_star", "#00b894", "o", "g(1-g): star"), ("gw_singles", "#00b894", "x", "g(1-g): singles"),
                          ("r_star", "#257de0", "o", "r: star (with g')"), ("r_singles", "#257de0", "x", "r: singles (with g')"),
                          ("g_pooled", "#f47230", "^", "g: pooled h(sum l_j)"), ("r_pooled", "#257de0", "^", "r: pooled")]:
        b.scatter(K + jit, [float(r[k]) for r in rows_], color=c, marker=mk, s=28, label=lab, alpha=0.85)
    b.set_xticks(sorted(set(K)))
    b.set_xlabel("number of factors K")
    b.set_ylabel("held-out R²")
    b.set_title("2. pooling: can the noise judgement be built from pairs of factors?", fontsize=9)
    b.grid(alpha=0.3)
    b.legend(fontsize=7, ncol=2)
    fig.suptitle("exact filter, rows with ≥ 2 tokens seen (scripts/paper5_g_exact.py)", fontsize=10)
    fig.tight_layout()
    path = csv_path.with_suffix(".png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="folders with a config.yaml (default: every run under --docs)")
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"))
    ap.add_argument("--out", default=None, help="default <docs>/g_exact.csv")
    ap.add_argument("--seqs", type=int, default=4000)
    ap.add_argument("--rows", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    docs = Path(a.docs)
    out = Path(a.out) if a.out else docs / "g_exact.csv"
    if not a.plot_only:
        folders = [Path(f) for f in a.folders] or sorted(c.parent for c in docs.rglob("config.yaml"))
        lines = []
        for f in folders:
            try:
                row = run_row(f, a.seqs, a.rows, a.seed)
            except Exception as e:  # keep going over the other runs
                print(f"{f}: FAILED ({type(e).__name__}: {e})", flush=True)
                continue
            if row is None:
                continue
            try:
                row["run"] = f.resolve().relative_to(docs.resolve()).as_posix()
            except ValueError:
                pass
            lines.append(row)
            print("  ".join(f"{k} {row[k]}" for k in FIELDS), flush=True)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(lines)
        print(f"wrote {out}")
    print(f"wrote {plot(out)}")


if __name__ == "__main__":
    main()
