"""Two small exact-belief checks behind the log-linear section of docs/5-factor/README.md (numpy only).

    python scripts/paper5_loglinear_checks.py pairs      # 1M+2B: size vs loss weight of each pair type
    python scripts/paper5_loglinear_checks.py ceiling    # 2B: joint-belief R^2 of a perfect factored rep.

pairs    For the 1M+2B escape run's process (eps 0.5): the 432-style table P(S_M, Y_B1, Y_B2 | h)
         (Mess3 state, Bloch next sub-tokens), the variance of log(table) in each ANOVA term, and the
         next-token KL(bayes || max-ent model) that keeps all single-factor marginals plus only the
         Mess3-Bloch pairs, only the Bloch-Bloch pair, or both. Says whether a term that is easy to
         read linearly (large variance) is also the one that matters for prediction.
ceiling  For the 2B gap runs at eps 0 and 0.2: held-out R^2 of the joint belief (9 dims) regressed
         linearly on the two factor beliefs (3 + 3), and with their pairwise products added. The first
         is the joint-belief R^2 a model holding exactly the factor beliefs would get; compare with the
         runs' `belief` probe. Sequences are sampled here, not the runs' eval set (positions 0..7).
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.processes import build_process  # noqa: E402

DOCS = ROOT / "docs" / "5-factor"


def sample_beliefs(proc, n_seq: int, n_pos: int, seed: int = 0) -> np.ndarray:
    """Exact joint beliefs before tokens 1..n_pos (positions 0..n_pos-1), stacked: (n_seq*n_pos, d)."""
    rng = np.random.default_rng(seed)
    E = proc.T.sum(2)
    eta = np.broadcast_to(proc.eta0, (n_seq, proc.n_states)).copy()
    out = [eta.copy()]
    for _ in range(n_pos - 1):
        p = np.clip(eta @ E.T, 0, None)
        p /= p.sum(1, keepdims=True)
        x = (p.cumsum(1) > rng.random((n_seq, 1))).argmax(1)
        eta = np.einsum("ns,nst->nt", eta, proc.T[x])
        eta /= eta.sum(1, keepdims=True)
        out.append(eta.copy())
    return np.concatenate(out)


def r2(Y, Yh):
    return float(1 - ((Y - Yh) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def heldout_r2(X, Y, seed=0, test_frac=0.2):
    n = len(X)
    p = np.random.default_rng(seed).permutation(n)
    te, tr = p[: int(n * test_frac)], p[int(n * test_frac):]
    Xa = np.c_[np.ones(n), X]
    W = np.linalg.lstsq(Xa[tr], Y[tr], rcond=None)[0]
    return r2(Y[te], Xa[te] @ W)


# ---------------------------------------------------------------------------

def pairs(n_seq: int):
    cfg = yaml.safe_load(open(DOCS / "escape" / "1M+2B" / "config.yaml"))
    proc = build_process(cfg["process"])
    fs = [build_process(f) for f in cfg["process"]["factors"]]
    eps, V = float(cfg["process"]["noise"]), proc.vocab_size
    a, b = 1 - eps - eps / (V - 1), eps / (V - 1)
    E = [f.T.sum(2).T for f in fs]  # E[s, z]
    shape = (3, 4, 4)
    J = sample_beliefs(proc, n_seq, int(cfg["data"]["ctx_len"]))
    G = np.einsum("nabc,bB,cC->naBC", J.reshape(-1, 3, 3, 3), E[1], E[2]).reshape(len(J), -1)
    G = np.clip(G, 1e-300, None)

    def predict(Q):  # table -> noisy joint next-token distribution (factor 1 least significant)
        clean = np.einsum("naBC,aA->nCBA", Q.reshape(-1, *shape), E[0]).reshape(len(Q), V)
        return a * clean + b
    P = predict(G)
    assert np.allclose(P, np.clip(J @ proc.T.sum(2).T, 0, None), atol=1e-10), "table does not reproduce Bayes"

    def kl(Q):
        return float(np.mean(np.sum(P * (np.log(P) - np.log(predict(Q))), 1)))

    def helmert(n):
        q, _ = np.linalg.qr((np.eye(n) - 1.0 / n)[:, : n - 1])
        return q
    Hq = [helmert(n) for n in shape]
    u = [np.full((n, 1), 1 / np.sqrt(n)) for n in shape]

    def basis(S):
        M = np.ones((1, 1))
        for i in range(3):
            M = np.kron(M, Hq[i] if i in S else u[i])
        return M
    Lc = np.log(G) - np.log(G).mean(0)
    tot = (Lc ** 2).sum()
    print(f"1M+2B, eps {eps}, {len(G)} contexts: variance of log(table) by term")
    print("  term      coords   share    per coord")
    for S, name in [((0,), "M"), ((1,), "B1"), ((2,), "B2"), ((0, 1), "M-B1"), ((0, 2), "M-B2"),
                    ((1, 2), "B1-B2"), ((0, 1, 2), "M-B1-B2")]:
        Bs = basis(S)
        v = ((Lc @ Bs) ** 2).sum() / tot
        print(f"  {name:8s} {Bs.shape[1]:6d}   {v:.4f}   {v / Bs.shape[1]:.5f}")

    def maxent(pair_set, iters=500, tol=1e-12):
        Gs = G.reshape(-1, *shape)
        Q = np.full_like(Gs, 1 / G.shape[1])
        cons = [(i,) for i in range(3)] + list(pair_set)
        ax = {c: tuple(k + 1 for k in range(3) if k not in c) for c in cons}
        tg = {c: Gs.sum(ax[c], keepdims=True) for c in cons}
        for _ in range(iters):
            worst = 0.0
            for c in cons:
                r = tg[c] / Q.sum(ax[c], keepdims=True)
                worst = max(worst, float(np.abs(r - 1).max()))
                Q = Q * r
            if worst < tol:
                break
        return Q.reshape(G.shape)
    print("next-token KL(bayes || max-ent with all single marginals + these pairs), nats/token")
    res = {}
    for ps, name in [((), "none (= product of marginals)"), (((0, 1), (0, 2)), "Mess3-Bloch pairs"),
                     (((1, 2),), "Bloch-Bloch pair"), (((0, 1), (0, 2), (1, 2)), "all pairs")]:
        res[name] = kl(maxent(ps))
        print(f"  {name:30s} {res[name]:.3e}")
    base = res["none (= product of marginals)"]
    print(f"share of the factored gap closed: Mess3-Bloch {1 - res['Mess3-Bloch pairs'] / base:.2f}, "
          f"Bloch-Bloch {1 - res['Bloch-Bloch pair'] / base:.2f}")


def ceiling(n_seq: int):
    print("2B: joint belief (9) regressed on the factor beliefs (3 + 3), held-out R^2")
    for tag in ["b3_eps0", "b3_eps0.2"]:
        cfg = yaml.safe_load(open(DOCS / "gap" / tag / "config.yaml"))
        J = sample_beliefs(build_process(cfg["process"]), n_seq, int(cfg["data"]["ctx_len"]))
        m = J.reshape(-1, 3, 3)
        f0, f1 = m.sum(2), m.sum(1)
        F = np.c_[f0, f1]
        prod = np.einsum("ni,nj->nij", f0, f1).reshape(len(J), -1)
        print(f"  {tag:10s} linear {heldout_r2(F, J):.3f} | + products {heldout_r2(np.c_[F, prod], J):.4f} "
              f"| product of marginals vs joint (no fit) {r2(J, prod):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", help="pairs and/or ceiling (default: both)")
    ap.add_argument("--n-seq", type=int, default=8192)
    a = ap.parse_args(argv)
    for w in a.what or ["pairs", "ceiling"]:
        if w not in ("pairs", "ceiling"):
            ap.error(f"unknown check {w!r}: choose pairs or ceiling")
        {"pairs": pairs, "ceiling": ceiling}[w](a.n_seq)


if __name__ == "__main__":
    main()
