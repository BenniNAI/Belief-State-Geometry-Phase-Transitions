"""Log-linear (ANOVA) view of the paper5 joint belief: no training, numpy only.

    python scripts/paper5_loglinear.py                 # eps 0.02 0.1 0.5
    python scripts/paper5_loglinear.py 0.5 --n-seq 2000 --plot docs/5-factor/loglinear.png

The 5-factor process of configs/paper5_noise.yaml (3 Mess3 + 2 Bloch Walks behind the Eq. 33
noisy channel). For every context we take the exact joint belief and replace each Bloch Walk's
3-dim predictive vector by its next sub-token distribution (4 outcomes; the 3x4 emission map has
rank 3, so nothing is lost). That gives a positive 432-cell table

    G(s1, s2, s3, y4, y5 | h)   (3 x 3 x 3 x 4 x 4)

whose log is split into ANOVA terms of order 0..5 (orthonormal sum-to-zero bases; dims
1, 12, 57, 134, 156, 72). The script reports:

  1. variance of log G across contexts in each order
  2. how much of the top-k log-PCA subspace lies in the order <= 1 / <= 2 subspaces (k = 12, 69):
     mean cos^2 of the principal angles
  3. next-token KL(bayes || approx), nats per joint token, of
       - log-PCA and probability-PCA reconstructions for every n (dense)
       - least-squares log-linear truncations at order 1 and 2 (the "exact truncations")
       - product of the true factor marginals (KL-optimal order 1 for the table)
       - max-entropy model matching all pairwise marginals (iterative proportional fitting)
Predictions are mapped to joint tokens and passed through the noisy channel, like Bayes.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.processes import bloch_walk, mess3  # noqa: E402

SHAPE = (3, 3, 3, 4, 4)
V = 432


def factors():
    return [mess3(0.15, 0.6) for _ in range(3)] + [bloch_walk(1.0, 3.0) for _ in range(2)]


def emis(p):
    return p.T.sum(axis=2).T  # E[s, z] = P(z | state s) = T[z, s, :] @ 1


def step(eta, z, fs, a, b):
    """Unnormalised eta @ T'[x] with T'[x] = a kron_i T_i[z_i] + b kron_i Tnet_i (Eq. 33)."""
    tx, tn = eta, eta
    for i in range(5):
        lhs = "n" + "abcde"[:i] + "x" + "abcde"[i + 1:]
        rhs = "n" + "abcde"[:i] + "y" + "abcde"[i + 1:]
        tx = np.einsum(f"{lhs},nxy->{rhs}", tx, fs[i].T[z[i]])
        tn = np.einsum(f"{lhs},xy->{rhs}", tn, fs[i].T_net)
    return a * tx + b * tn


def sample_tables(eps: float, n_seq: int, ctx: int, seed: int):
    """Sample n_seq noisy sequences; return tables G (n_seq*ctx, 432) after 1..ctx tokens."""
    rng = np.random.default_rng(seed)
    fs = factors()
    E = [emis(f) for f in fs]
    Tn = [f.T_net for f in fs]
    a = 1.0 - eps - eps / (V - 1)
    b = eps / (V - 1)
    eta = np.broadcast_to(np.einsum("a,b,c,d,e->abcde", *[f.eta0 for f in fs]),
                          (n_seq, 3, 3, 3, 3, 3)).copy()
    sub = "abcde"
    out = []
    for _ in range(ctx):
        clean = np.einsum("nabcde,aA,bB,cC,dD,eE->nEDCBA", eta, *E).reshape(n_seq, V)
        p = a * clean + b  # (1-eps) p + eps/(V-1) (1 - p)
        p = p / p.sum(1, keepdims=True)
        x = (p.cumsum(1) > rng.random((n_seq, 1))).argmax(1)
        z = [x % 3, x // 3 % 3, x // 9 % 3, x // 27 % 4, x // 108 % 4]  # factor 1 least significant
        new = step(eta, z, fs, a, b)
        eta = new / new.reshape(n_seq, -1).sum(1).reshape(-1, 1, 1, 1, 1, 1)
        G = np.einsum("nabcde,dD,eE->nabcDE", eta, E[3], E[4]).reshape(n_seq, V)
        out.append(G)
    G = np.stack(out, 1).reshape(-1, V)
    assert G.min() > -1e-12, G.min()
    return np.clip(G, 1e-300, None), E, a, b


def predict(Q, E, a, b):
    """Table(s) (n, 432) -> noisy joint next-token distributions (n, 432)."""
    Q = Q.reshape(-1, *SHAPE)
    clean = np.einsum("nabcDE,aA,bB,cC->nEDCBA", Q, *E[:3]).reshape(len(Q), V)
    return a * clean + b


def kl(P, Q):
    return float(np.mean(np.sum(P * (np.log(P) - np.log(Q)), 1)))


def order_bases():
    """Orthonormal bases B[k] (432 x d_k) of the ANOVA order-k subspaces (C-order flattening)."""
    def helmert(n):
        M = np.eye(n) - 1.0 / n
        q, _ = np.linalg.qr(M[:, : n - 1])
        return q
    Q = [helmert(n) for n in SHAPE]
    u = [np.full((n, 1), 1 / np.sqrt(n)) for n in SHAPE]
    B = {k: [] for k in range(6)}
    for A in itertools.product([0, 1], repeat=5):
        M = np.ones((1, 1))
        for i, inA in enumerate(A):
            M = np.kron(M, Q[i] if inA else u[i])
        B[sum(A)].append(M)
    return {k: np.concatenate(v, 1) for k, v in B.items()}


def ipf_pairwise(G, iters=300, tol=1e-12):
    Gs = G.reshape(-1, *SHAPE)
    Q = np.full_like(Gs, 1.0 / V)
    pairs = list(itertools.combinations(range(5), 2))
    targets = {}
    for i, j in pairs:
        ax = tuple(k + 1 for k in range(5) if k not in (i, j))
        targets[(i, j)] = Gs.sum(ax, keepdims=True)
    for it in range(iters):
        worst = 0.0
        for i, j in pairs:
            ax = tuple(k + 1 for k in range(5) if k not in (i, j))
            m = Q.sum(ax, keepdims=True)
            r = targets[(i, j)] / m
            worst = max(worst, float(np.abs(r - 1).max()))
            Q = Q * r
        if worst < tol:
            break
    return Q.reshape(-1, V), it + 1, worst


def analyse(eps, n_seq, ctx, seed, n_max=120):
    G, E, a, b = sample_tables(eps, n_seq, ctx, seed)
    P = predict(G, E, a, b)
    L = np.log(G)
    B = order_bases()
    res = {"eps": eps, "rows": len(G)}

    Lc = L - L.mean(0)
    tot = (Lc ** 2).sum() / len(L)
    res["var_by_order"] = {k: float(((Lc @ B[k]) ** 2).sum() / len(L) / tot) for k in range(6)}

    # PCA of log tables (raw, as the notes) and of probability tables
    _, sL, VtL = np.linalg.svd(Lc, full_matrices=False)
    mu_p = G.mean(0)
    _, sP, VtP = np.linalg.svd(G - mu_p, full_matrices=False)
    B1 = np.concatenate([B[0], B[1]], 1)
    B2 = np.concatenate([B1, B[2]], 1)
    res["overlap"] = {}
    for k, Bk, name in [(12, B1, "<=1"), (13, B1, "<=1"), (69, B2, "<=2"), (70, B2, "<=2")]:
        U = VtL[:k].T
        res["overlap"][f"top{k} log-PCs in order {name}"] = float((Bk.T @ U) ** 2).sum() / min(k, Bk.shape[1]) \
            if False else float(((Bk.T @ U) ** 2).sum() / min(k, Bk.shape[1]))
    # order mass of each log-PC
    res["pc_order_mass"] = np.stack([((B[k].T @ VtL[:n_max].T) ** 2).sum(0) for k in range(6)], 1)
    res["sv_log"] = sL[:n_max]

    ns = np.arange(1, n_max + 1)
    klL, klP = [], []
    for n in ns:
        R = L.mean(0) + (Lc @ VtL[:n].T) @ VtL[:n]
        Q = np.exp(R - R.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
        klL.append(kl(P, predict(Q, E, a, b)))
        R = mu_p + ((G - mu_p) @ VtP[:n].T) @ VtP[:n]
        Q = np.clip(R, 1e-12, None); Q /= Q.sum(1, keepdims=True)
        klP.append(kl(P, predict(Q, E, a, b)))
    res["ns"], res["kl_logpca"], res["kl_probpca"] = ns, np.array(klL), np.array(klP)

    def from_log(R):
        Q = np.exp(R - R.max(1, keepdims=True))
        return Q / Q.sum(1, keepdims=True)
    refs = {}
    refs["LS order 1 (exact truncation)"] = kl(P, predict(from_log(L @ B1 @ B1.T), E, a, b))
    refs["LS order <=2 (exact truncation)"] = kl(P, predict(from_log(L @ B2 @ B2.T), E, a, b))
    Gs = G.reshape(-1, *SHAPE)
    marg = [Gs.sum(tuple(k + 1 for k in range(5) if k != i)) for i in range(5)]
    prod = np.einsum("na,nb,nc,nd,ne->nabcde", *marg).reshape(-1, V)
    refs["product of true marginals"] = kl(P, predict(prod, E, a, b))
    Q2, it, worst = ipf_pairwise(G)
    refs["max-ent pairwise marginals"] = kl(P, predict(Q2, E, a, b))
    res["ipf"] = (it, worst)
    res["refs"] = refs
    # same comparisons on the table itself (KL between tables)
    res["table_kl"] = {
        "LS order 1": kl(G, from_log(L @ B1 @ B1.T)),
        "product of marginals": kl(G, prod),
        "LS order <=2": kl(G, from_log(L @ B2 @ B2.T)),
        "max-ent pairwise": kl(G, Q2),
    }
    return res


def check_against_bsg(eps=0.5, tokens=(5, 100, 431, 27, 0)):
    """Next-token distribution after a fixed token sequence: this module vs the joint bsg process."""
    import yaml
    from bsg.processes import build_process
    cfg = yaml.safe_load(open(ROOT / "configs" / "paper5_noise.yaml"))
    spec = dict(cfg["process"]); spec["noise"] = eps
    proc = build_process(spec)
    fs = factors()
    E = [emis(f) for f in fs]
    a = 1.0 - eps - eps / (V - 1); b = eps / (V - 1)
    eta_j = proc.eta0.copy()
    eta = np.einsum("a,b,c,d,e->abcde", *[f.eta0 for f in fs])[None]
    err = 0.0
    for x in tokens:
        p_bsg = eta_j @ proc.T.sum(2).T
        Gp = np.einsum("nabcde,dD,eE->nabcDE", eta, E[3], E[4]).reshape(1, V)
        err = max(err, float(np.abs(p_bsg - predict(Gp, E, a, b)[0]).max()))
        eta_j = eta_j @ proc.T[x]; eta_j /= eta_j.sum()
        z = [np.array([v]) for v in (x % 3, x // 3 % 3, x // 9 % 3, x // 27 % 4, x // 108 % 4)]
        eta = step(eta, z, fs, a, b); eta /= eta.sum()
    return err


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eps", nargs="*", type=float, default=[0.02, 0.1, 0.5])
    ap.add_argument("--n-seq", type=int, default=3000)
    ap.add_argument("--ctx", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        print("max |p_bsg - p_here| along a test sequence:", check_against_bsg())
    results = []
    for eps in a.eps:
        r = analyse(eps, a.n_seq, a.ctx, a.seed)
        results.append(r)
        print(f"\n=== eps {eps}  ({r['rows']} contexts) ===")
        print("variance of log table by order:",
              ", ".join(f"{k}: {v:.4f}" for k, v in r["var_by_order"].items()))
        for k, v in r["overlap"].items():
            print(f"  {k}: {v:.4f}")
        m = r["pc_order_mass"]
        dom = m.argmax(1)
        print("  dominant order of log-PCs 1..80:", "".join(str(d) for d in dom[:80]))
        print("next-token KL(bayes || approx):")
        for k, v in r["refs"].items():
            print(f"  {k:38s} {v:.3e}")
        print(f"  (IPF: {r['ipf'][0]} sweeps, max marginal ratio error {r['ipf'][1]:.1e})")
        print("table KL(G || approx):", ", ".join(f"{k} {v:.3e}" for k, v in r["table_kl"].items()))
        ns = r["ns"]
        for n in [2, 5, 8, 10, 11, 12, 13, 14, 20, 30, 50, 60, 66, 68, 69, 70, 72, 80, 100, 120]:
            if n <= ns[-1]:
                print(f"  n={n:3d}  logPCA {r['kl_logpca'][n-1]:.3e}  probPCA {r['kl_probpca'][n-1]:.3e}")
    if a.plot:
        plot(results, a.plot)


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#d62728", "#8c564b"]
    fig, ax = plt.subplots(2, len(results), figsize=(5 * len(results), 8), squeeze=False)
    for c, r in enumerate(results):
        a0 = ax[0, c]
        a0.semilogy(r["ns"], r["kl_probpca"], color=cols[0], label="probability PCA")
        a0.semilogy(r["ns"], r["kl_logpca"], color=cols[1], label="log-probability PCA")
        ls = {"LS order 1 (exact truncation)": (cols[0], ":"), "LS order <=2 (exact truncation)": (cols[1], ":"),
              "product of true marginals": ("k", "--"), "max-ent pairwise marginals": ("k", "-.")}
        for k, (col, st) in ls.items():
            a0.axhline(r["refs"][k], color=col, ls=st, lw=1.2, label=k)
        for n in (12, 69):
            a0.axvline(n, color="grey", lw=0.6)
        a0.set_title(f"eps = {r['eps']}")
        a0.set_xlabel("number of principal components")
        a0.set_ylabel("next-token KL (nats / joint token)")
        a1 = ax[1, c]
        m = r["pc_order_mass"]
        bottom = np.zeros(len(m))
        for k in range(6):
            a1.bar(np.arange(1, len(m) + 1), m[:, k], bottom=bottom, width=1.0, color=cols[k], label=f"order {k}")
            bottom += m[:, k]
        for n in (12, 69):
            a1.axvline(n + 0.5, color="k", lw=0.8)
        a1.set_xlabel("log-PC index")
        a1.set_ylabel("share of PC in each ANOVA order")
        a1.set_xlim(0.5, len(m) + 0.5)
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(fontsize=7, ncol=3)
    fig.suptitle("paper5 process: log-linear orders of the 432-cell table P(S1,S2,S3,Y4,Y5 | h)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
