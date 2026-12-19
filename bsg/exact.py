"""Exact filtering of noisy uncoupled product processes, and the exact parts of the step from the
factored predictor to Bayes (numpy, float64; no torch).

Shared by the in-training extras (bsg.extras) and the analysis scripts (scripts/paper5_*.py):

  Exact          factor-by-factor filter split into the genuine and the noise branch of the noisy
                 channel (g = P(last token genuine), the two readings of a token, the BK filter)
  row_quantities per-row exact quantities: g, g_prev, r, shift, corr1, marg1 ...
  parts          the step log b - log f split into first order and one part per pair type, in the
                 Fisher metric at f (FisherFit: least squares onto these directions)
  AdjustedFit    the same fit corrected for how much of the factored signal a model has
  shortcut_directions  the first-order part split into what E[r | g] (or E[r | g, g_prev]) gives
                 and the rest (scripts/paper5_g_shortcut.py)
"""
from __future__ import annotations

import itertools

import numpy as np

from .processes import build_process, noise_distribution

MIN_T = 2  # r needs two seen tokens


# ---------------------------------------------------------------------------
# Exact filter
# ---------------------------------------------------------------------------

class Exact:
    """Exact filtering of an uncoupled product behind a noisy channel, factor by factor, split into the
    genuine branch (a * eta T[x]) and the noise branch (b_x * eta T_net)."""

    def __init__(self, spec: dict):
        if spec.get("type") != "product" or spec.get("couplings"):
            raise ValueError("needs an uncoupled product process")
        self.factors = [build_process(f) for f in spec["factors"]]
        self.K = len(self.factors)
        self.dims = [f.n_states for f in self.factors]
        self.vocab = [f.vocab_size for f in self.factors]
        self.hmm = [f.is_hmm for f in self.factors]
        self.shape = tuple(d if h else v for d, h, v in zip(self.dims, self.hmm, self.vocab))
        self.V = int(np.prod(self.vocab))
        eps = float(spec.get("noise", 0.0) or 0.0)
        if eps > 0 and spec.get("noise_dist") is not None:
            self.a, self.b = 1.0 - eps, eps * noise_distribution(spec["noise_dist"], self.V)
        else:
            self.a, self.b = 1.0 - eps - eps / (self.V - 1), np.full(self.V, eps / (self.V - 1))
        self.T = [f.T for f in self.factors]  # (V_i, d_i, d_i)
        self.Tn = [f.T_net for f in self.factors]
        self.E = [f.T.sum(axis=2).T for f in self.factors]  # E[s, z] = P(sub-token z | state s)
        eta0 = self.factors[0].eta0
        for f in self.factors[1:]:
            eta0 = np.kron(eta0, f.eta0)
        self.eta0 = eta0
        L, U = "abcdefgh"[: self.K], "ABCDEFGH"[: self.K]
        tab = "".join(L[i] if self.hmm[i] else U[i] for i in range(self.K))
        g = [i for i in range(self.K) if not self.hmm[i]]
        h = [i for i in range(self.K) if self.hmm[i]]
        self._to_table = ",".join([f"n{L}"] + [f"{L[i]}{U[i]}" for i in g]) + f"->n{tab}"
        self._to_table_ops = [self.E[i] for i in g]
        self._predict = ",".join([f"n{tab}"] + [f"{L[i]}{U[i]}" for i in h]) + "->n" + U[::-1]
        self._predict_ops = [self.E[i] for i in h]

    # tables (HMM factors: hidden state; GHMM factors: next sub-token) and predictions
    def table(self, eta: np.ndarray) -> np.ndarray:
        e = eta.reshape(len(eta), *self.dims)
        return np.einsum(self._to_table, e, *self._to_table_ops).reshape(len(eta), -1)

    def predict(self, Q: np.ndarray) -> np.ndarray:
        clean = np.einsum(self._predict, Q.reshape(-1, *self.shape), *self._predict_ops)
        return self.a * clean.reshape(len(Q), self.V) + self.b

    # branches
    def split(self, x: np.ndarray) -> list[np.ndarray]:
        z = []
        for v in self.vocab:
            z.append(x % v)
            x = x // v
        return z

    def _apply(self, eta: np.ndarray, mats, batched: bool) -> np.ndarray:
        e = eta.reshape(len(eta), *self.dims)
        for i, M in enumerate(mats):
            e = np.moveaxis(e, i + 1, -1)
            e = np.einsum("n...a,nab->n...b" if batched else "n...a,ab->n...b", e, M)
            e = np.moveaxis(e, -1, i + 1)
        return e.reshape(len(eta), -1)

    def clean(self, eta, x):
        """Unnormalised eta T[x]: the genuine branch without the factor a."""
        return self._apply(eta, [T[z] for T, z in zip(self.T, self.split(x))], True)

    def net(self, eta):
        """eta T_net: the noise branch (the token says nothing)."""
        return self._apply(eta, self.Tn, False)

    def step(self, eta, x):
        new = self.a * self.clean(eta, x) + self.b[x][:, None] * self.net(eta)
        return new / new.sum(1, keepdims=True)

    def genuine(self, eta, x):
        """P(token x genuine | belief eta before it), and the two branches' normalised beliefs."""
        A, N = self.clean(eta, x), self.net(eta)
        mA = A.sum(1)
        g = self.a * mA / (self.a * mA + self.b[x] * N.sum(1))
        return g, A / np.maximum(mA, 1e-300)[:, None], N / N.sum(1, keepdims=True)

    def likelihood(self, eta, x):
        return self.a * self.clean(eta, x).sum(1) + self.b[x]

    def product(self, eta):
        """Product of the factor marginals of joint beliefs (n, d)."""
        e = eta.reshape(len(eta), *self.dims)
        out = None
        for i in range(self.K):
            m = e.sum(tuple(j + 1 for j in range(self.K) if j != i))
            out = m if out is None else (out[:, :, None] * m[:, None, :]).reshape(len(eta), -1)
        return out

    def factored(self, tokens: np.ndarray) -> np.ndarray:
        """Boyen-Koller filter (exact update, then product of marginals): beliefs (n, L+1, d)."""
        n, L = tokens.shape
        eta = self.product(np.broadcast_to(self.eta0, (n, len(self.eta0))).copy())
        out = [eta]
        for t in range(L):
            eta = self.product(self.step(eta, tokens[:, t]))
            out.append(eta)
        return np.stack(out, 1)

    def sample(self, n: int, L: int, rng) -> tuple[np.ndarray, np.ndarray]:
        """Tokens (n, L) and exact beliefs (n, L+1, d) after 0..L tokens."""
        eta = np.broadcast_to(self.eta0, (n, len(self.eta0))).copy()
        beliefs, tokens = [eta], []
        for _ in range(L):
            p = self.predict(self.table(eta))
            p = p / p.sum(1, keepdims=True)
            x = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), self.V - 1)
            tokens.append(x)
            eta = self.step(eta, x)
            beliefs.append(eta)
        return np.stack(tokens, 1), np.stack(beliefs, 1)


def order1_basis(shape) -> np.ndarray:
    """Orthonormal basis (cells, sum(n_i - 1)) of the order-1 ANOVA subspace (C-order cells)."""
    def helmert(n):
        q, _ = np.linalg.qr((np.eye(n) - 1.0 / n)[:, : n - 1])
        return q
    cols = []
    for i in range(len(shape)):
        M = np.ones((1, 1))
        for j, n in enumerate(shape):
            M = np.kron(M, helmert(n) if j == i else np.full((n, 1), 1 / np.sqrt(n)))
        cols.append(M)
    return np.concatenate(cols, 1)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def marginals(ex: Exact, eta: np.ndarray) -> list[np.ndarray]:
    e = eta.reshape(len(eta), *ex.dims)
    return [e.sum(tuple(j + 1 for j in range(ex.K) if j != i)) for i in range(ex.K)]


def row_quantities(ex: Exact, eta2, eta1, eta_t, x_prev, x_t, bk) -> tuple[dict, dict, dict]:
    """Per-row quantities from the beliefs after t-2, t-1, t tokens, the last two tokens and the
    factored filter's belief after t tokens. Returns (probe targets, extra per-row sizes, checks)."""
    g, nowA, nowN = ex.genuine(eta1, x_t)
    g_prev, belA, belN = ex.genuine(eta2, x_prev)
    mix = g_prev[:, None] * belA + (1 - g_prev[:, None]) * belN
    lA, lN = ex.likelihood(belA, x_t), ex.likelihood(belN, x_t)
    s = g_prev * lA / (g_prev * lA + (1 - g_prev) * lN)
    r = s - g_prev
    # the revision's shift of each factor's marginal at t-1: r (m_genuine - m_noise)
    dprev = [mA - mN for mA, mN in zip(marginals(ex, belA), marginals(ex, belN))]
    shift = np.concatenate([r[:, None] * d for d in dprev], 1)
    # the covariance the last token leaves between factors i, j: g (1 - g) d_i d_j^T
    dnow = [mA - mN for mA, mN in zip(marginals(ex, nowA), marginals(ex, nowN))]
    sq = [(d * d).sum(1) for d in dnow]
    cov = (g * (1 - g)) ** 2 * sum(sq[i] * sq[j] for i in range(ex.K) for j in range(i + 1, ex.K))
    B1 = order1_basis(ex.shape)
    lprod = np.log(np.maximum(ex.table(ex.product(eta_t)), 1e-300))
    lbk = np.log(np.maximum(ex.table(bk), 1e-300))
    T = {"g": g, "logit_g": logit(g), "g_prev": g_prev, "r": r, "logit_r": logit(s) - logit(g_prev),
         "shift": shift, "corr1": (lprod - lbk) @ B1, "marg1": lprod @ B1}
    T = {k: (v[:, None] if v.ndim == 1 else v) for k, v in T.items()}
    sizes = {"|shift|^2": (shift ** 2).sum(1), "|cov|^2": cov}
    checks = {"branch mixture vs Bayes": float(np.abs(mix - eta1).max()),
              "branch step vs Bayes": float(np.abs(ex.step(eta1, x_t) - eta_t).max())}
    return T, sizes, checks


def check(checks: dict, tol: float = 1e-8) -> None:
    bad = {k: v for k, v in checks.items() if not v < tol}
    if bad:
        raise RuntimeError("exact quantities do not reproduce the references: " + ", ".join(
            f"{k} {v:.1e}" for k, v in bad.items()))


# ---------------------------------------------------------------------------
# Parts of the step to Bayes
# ---------------------------------------------------------------------------

def _msum(X: np.ndarray, keep: tuple, K: int) -> np.ndarray:
    """Sum a batch of tables (n, *shape) over the factors not in `keep` (keeping the axes)."""
    axes = tuple(k + 1 for k in range(K) if k not in keep)
    return X.sum(axes, keepdims=True) if axes else X


def ipf(G: np.ndarray, shape, margins, iters: int = 1000, tol: float = 1e-10) -> np.ndarray:
    """Max-entropy tables with the given marginals of G (iterative proportional fitting).
    G: (n, prod(shape)); margins: tuples of factor indices."""
    K = len(shape)
    Gs = G.reshape(-1, *shape)
    Q = np.full_like(Gs, 1.0 / G.shape[1])
    tgt = {m: _msum(Gs, m, K) for m in margins}
    for _ in range(iters):
        worst = 0.0
        for m in margins:
            r = tgt[m] / np.maximum(_msum(Q, m, K), 1e-300)
            worst = max(worst, float(np.abs(r - 1).max()))
            Q = Q * r
        if worst < tol:
            break
    return Q.reshape(G.shape)


def pair_types(hmm: list[bool]) -> dict[str, list[tuple]]:
    """Pair type -> its factor pairs, e.g. {'ghmm-hmm': [(0, 3), ...], ...}; types in a fixed order."""
    out = {}
    for p, q in itertools.combinations(range(len(hmm)), 2):
        kind = "-".join(sorted("hmm" if hmm[x] else "ghmm" for x in (p, q)))
        out.setdefault(kind, []).append((p, q))
    order = ["ghmm-ghmm", "ghmm-hmm", "hmm-hmm"]
    return {k: out[k] for k in order if k in out}


def centre(U: np.ndarray, f: np.ndarray) -> np.ndarray:
    return U - (f * U).sum(1, keepdims=True)


def pair_names(hmm: list[bool]) -> dict[str, str]:
    """Name of each single pair -> its pair type, e.g. {'ghmm-ghmm:3-4': 'ghmm-ghmm', ...} (factor
    indices as in the process spec), in the order of pair_types."""
    return {f"{kind}:{p}-{q}": kind for kind, pairs in pair_types(hmm).items() for p, q in pairs}


def parts(G: np.ndarray, f: np.ndarray, b: np.ndarray, shape, hmm, predict,
          pairs: bool = False) -> dict[str, np.ndarray]:
    """Directions (n, V) in log-probability space, centred under f: 'bayes' (the whole step) and
    its parts 'first order' and one per pair type. pairs: also one per single pair (pair_names),
    that pair's marginals added to the first-order ones; a pair type with one pair gives the same
    direction twice. predict: tables (n, cells) -> (n, V)."""
    K = len(shape)
    lf = np.log(f)
    singles = [(i,) for i in range(K)]
    lp1 = np.log(predict(ipf(G, shape, singles)))
    out = {"bayes": centre(np.log(b) - lf, f), "first order": centre(lp1 - lf, f)}
    for kind, prs in pair_types(hmm).items():
        out[kind] = centre(np.log(predict(ipf(G, shape, singles + prs))) - lp1, f)
    if pairs:
        for name in pair_names(hmm):
            p, q = map(int, name.split(":")[1].split("-"))
            out[name] = centre(np.log(predict(ipf(G, shape, singles + [(p, q)]))) - lp1, f)
    return out


def pair_split(P: dict[str, np.ndarray], hmm) -> list[str]:
    """The directions of the split by single pair: first order and every pair."""
    return ["first order"] + [k for k in pair_names(hmm) if k in P]


def type_split(P: dict[str, np.ndarray], hmm) -> list[str]:
    """The directions of the split by pair type: first order and every pair type."""
    return ["first order"] + [k for k in pair_types(hmm) if k in P]


def inner(f: np.ndarray, U: np.ndarray, W: np.ndarray) -> float:
    """Fisher inner product at f, averaged over rows."""
    return float((f * U * W).sum(1).mean())


class FisherFit:
    """Least squares in the Fisher metric at f onto fixed directions."""

    def __init__(self, f: np.ndarray, dirs: dict[str, np.ndarray]):
        self.f, self.names, self.dirs = f, list(dirs), list(dirs.values())
        self.gram = np.array([[inner(f, u, w) for w in self.dirs] for u in self.dirs])

    def fit(self, delta: np.ndarray) -> tuple[dict[str, float], float]:
        """Coefficients and the orthogonal error 1/2 |delta - sum c_i u_i|^2."""
        h = np.array([inner(self.f, u, delta) for u in self.dirs])
        c = np.linalg.lstsq(self.gram, h, rcond=None)[0]
        r = delta - sum(ci * u for ci, u in zip(c, self.dirs))
        return dict(zip(self.names, map(float, c))), 0.5 * inner(self.f, r, r)

    def correlations(self) -> list[list[float]]:
        d = np.sqrt(np.diag(self.gram))
        return (self.gram / np.outer(d, d)).tolist()


def references(P: dict[str, np.ndarray], f: np.ndarray, b: np.ndarray,
               names: list[str] | None = None) -> tuple[FisherFit, dict]:
    """Fit object for the parts (names; default every direction but 'bayes'), and the reference
    numbers for fisher_split.json."""
    dirs = {k: P[k] for k in (names or [k for k in P if k != "bayes"])}
    fit = FisherFit(f, dirs)
    coef, resid = fit.fit(P["bayes"])
    fit.beta = coef
    gap = float((b * (np.log(b) - np.log(f))).sum(1).mean())
    refs = {
        "gap": gap,
        # size of each part as Bayes takes it: 1/2 |beta_i Delta_i|^2
        "half_sq_norm": {"bayes": 0.5 * inner(f, P["bayes"], P["bayes"]),
                         **{k: 0.5 * coef[k] ** 2 * inner(f, u, u) for k, u in dirs.items()}},
        "parts": fit.names,
        "correlations": fit.correlations(),
        "bayes_fit": {"coefficients": coef, "resid": resid},
    }
    return fit, refs


# ---------------------------------------------------------------------------
# The same fit for models that have not learned all of the factored signal
# ---------------------------------------------------------------------------

SIGNAL = "signal"  # log f itself, centred
PAIRS = "all pairs"  # log b - log(product of the exact marginals): every pair part together
MIN_SIGNAL = 0.05  # adjusted fractions are not defined (nan) below this share of the factored signal


def signal_directions(ex: Exact, fact: np.ndarray, f: np.ndarray, max_known: int = 2) -> dict[str, np.ndarray]:
    """What a model that knows only part of the factored prediction can look like, centred under f:
    'signal' = log f, and 'known:<i>' / 'known:<i>-<j>' = log of the factored prediction that knows
    only these factors' beliefs (the others at their prior; at most max_known of them, never all).
    fact: the factored filter's beliefs (n, d) behind f. Directions without any signal are left out."""
    mf = marginals(ex, fact)
    prior = marginals(ex, np.asarray(ex.eta0)[None])
    out = {SIGNAL: centre(np.log(f), f)}
    size = inner(f, out[SIGNAL], out[SIGNAL])
    for k in range(1, min(max_known, ex.K - 1) + 1):
        for S in itertools.combinations(range(ex.K), k):
            eta = None
            for i in range(ex.K):
                m = mf[i] if i in S else np.broadcast_to(prior[i], mf[i].shape)
                eta = m if eta is None else (eta[:, :, None] * m[:, None, :]).reshape(len(m), -1)
            u = centre(np.log(np.maximum(ex.predict(ex.table(eta)), 1e-300)), f)
            if inner(f, u, u) > 1e-12 * size:
                out["known:" + "-".join(map(str, S))] = u
    return out


def gram_matrix(f: np.ndarray, dirs: list[np.ndarray]) -> np.ndarray:
    """Fisher inner products of all directions with each other."""
    X = np.stack([(np.sqrt(f) * u).ravel() for u in dirs])
    return X @ X.T / len(f)


class AdjustedFit:
    """The split of the model's step, corrected for how much of the factored signal the model has.

    A faint copy of Bayes, log m = t log b + const, is at delta = t Delta - (1 - t) log f: the missing
    signal -(1 - t) log f is far longer than Delta and leaks into the plain coefficients. Here delta is
    fitted to the parts and, next to them, to the directions of signal_directions:

      delta ~ sum_i c_i Delta_i + a log f + sum_S a_S log f_S + r

    The factored signal of the model is then M = (1 + a) log f + sum_S a_S log f_S, and

      s = <M, log f> / |log f|^2     0 = predicts uniform, 1 = all of it (t for the faint copy)
      adj:<part> = c_i / (beta_i s)  beta_i: Bayes's own c_i / s

    adj:all pairs is the same from a fit with two parts, 'first order' and 'all pairs': 0 = product of
    the exact marginals, 1 = Bayes. Works from sums: gram over `names` (with 'bayes', PAIRS, SIGNAL,
    'known:...'), h = <u_i, delta>, dd = <delta, delta>. parts: the directions of the split."""

    def __init__(self, gram: np.ndarray, names: list[str], parts: list[str]):
        self.gram, self.parts = gram, list(parts)
        ix = {k: i for i, k in enumerate(names)}
        self.nuis = [ix[SIGNAL]] + [i for k, i in ix.items() if k.startswith("known:")]
        self.idx = [ix[p] for p in self.parts]
        self.idx2 = [ix["first order"], ix[PAIRS]]
        hb, bb = gram[:, ix["bayes"]], gram[ix["bayes"], ix["bayes"]]
        c, s, self.bayes_resid = self._solve(self.idx, hb, bb)
        c2, s2, _ = self._solve(self.idx2, hb, bb)
        self.beta, self.beta2 = c / s, c2 / s2

    def _solve(self, idx, h, dd):
        """Least squares on the directions idx and the signal ones: (coefficients of idx, s, resid)."""
        I = list(idx) + self.nuis
        d = np.sqrt(np.diag(self.gram)[I])  # unit directions: the parts are ~1e-3 of the signal
        G = self.gram[np.ix_(I, I)] / np.outer(d, d)
        c = np.linalg.lstsq(G, h[I] / d, rcond=1e-12)[0] / d
        k = len(idx)
        a = c[k:].copy()
        a[0] += 1
        L = self.nuis[0]
        return c[:k], float(a @ self.gram[self.nuis, L] / self.gram[L, L]), 0.5 * max(dd - float(c @ h[I]), 0.0)

    def values(self, h: np.ndarray, dd: float) -> dict[str, float]:
        """{'s', 'adj:<part>', 'adj:all pairs', 'adj:resid'} of one prediction."""
        c, s, resid = self._solve(self.idx, h, dd)
        c2, s2, _ = self._solve(self.idx2, h, dd)
        out = {"s": s}
        for p, ci, bi in zip(self.parts, c, self.beta):
            out[f"adj:{p}"] = float(ci / (bi * s)) if s > MIN_SIGNAL else float("nan")
        out[f"adj:{PAIRS}"] = float(c2[1] / (self.beta2[1] * s2)) if min(s, s2) > MIN_SIGNAL else float("nan")
        out["adj:resid"] = resid
        return out

    def _own_share(self, i: int, others: list[int]) -> float:
        I = [i] + others
        d = np.sqrt(np.diag(self.gram)[I])
        G = self.gram[np.ix_(I, I)] / np.outer(d, d)
        return float(1 - G[0, 1:] @ np.linalg.lstsq(G[1:, 1:], G[1:, 0], rcond=1e-12)[0])

    def info(self) -> dict:
        """The exact side: beta, and the share of each part's squared length that no other direction
        of the fit can imitate (noise in the model's output enters adj:<part> as 1 / sqrt(share))."""
        own = {p: self._own_share(i, [j for j in self.idx if j != i] + self.nuis) for p, i in zip(self.parts, self.idx)}
        own[PAIRS] = self._own_share(self.idx2[1], [self.idx2[0]] + self.nuis)
        return {"signal directions": len(self.nuis), "half_sq_norm of signal": 0.5 * float(self.gram[self.nuis[0], self.nuis[0]]),
                "beta": {**dict(zip(self.parts, self.beta.tolist())), PAIRS: float(self.beta2[1])},
                "own share": own, "bayes resid": self.bayes_resid}


def pairs_by_type(P: dict[str, np.ndarray], f: np.ndarray, beta: dict[str, float], hmm) -> dict:
    """Per pair type, from the fit by single pair (beta): the sum of the pairs' own sizes
    1/2 |beta_pair Delta_pair|^2 and the size of their sum 1/2 |sum_pairs beta_pair Delta_pair|^2.
    The two agree when the pairs are orthogonal in the Fisher metric; compare both with the type's
    own size from the fit by type."""
    out = {}
    for kind, prs in pair_types(hmm).items():
        names = [n for n, k in pair_names(hmm).items() if k == kind and n in beta]
        if not names:
            continue
        tot = sum(beta[n] * P[n] for n in names)
        out[kind] = {"pairs": len(names),
                     "sum of the pairs' sizes": float(sum(0.5 * beta[n] ** 2 * inner(f, P[n], P[n]) for n in names)),
                     "size of the pairs' sum": 0.5 * inner(f, tot, tot)}
    return out


# ---------------------------------------------------------------------------
# Binned conditional means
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


def conditional_mean(y: np.ndarray, cols: list[np.ndarray], n_bins: int) -> np.ndarray:
    """E[y | cols] by joint quantile bins (fitted on the same rows)."""
    idx = bin_index(cols, [edges(c, n_bins) for c in cols])
    n = int(idx.max()) + 1
    cnt = np.bincount(idx, minlength=n)
    return (np.bincount(idx, weights=y, minlength=n) / np.maximum(cnt, 1))[idx]


# ---------------------------------------------------------------------------
# Shortcut split of the first-order part
# ---------------------------------------------------------------------------

PROXIES = {"g": 1, "g,g_prev": 2}  # proxy -> how many variables rhat is binned in
N_BINS = {1: 40, 2: 15}


def shortcut_directions(ex: Exact, eta2, eta1, x_prev, x_t, f: np.ndarray) -> dict:
    """The first-order part split into what a proxy rhat = E[r | g] (or E[r | g, g_prev]) of the
    revision gives and the rest. Exactly, the belief after x_t is the mixture of the two readings of
    x_(t-1), each updated with x_t, weighted by s = g_prev + r; the proxy belief uses rhat for r.
    Returns {"g", "g_prev", "r", "eta_t" (the exact mixture, = Bayes), "first order" (as parts gives
    it), "proxies": {name: {"proxy", "resid", "eta2" (of r given the proxy's variables)}}}."""
    g, _, _ = ex.genuine(eta1, x_t)
    gp, belA, belN = ex.genuine(eta2, x_prev)
    lA, lN = ex.likelihood(belA, x_t), ex.likelihood(belN, x_t)
    s = gp * lA / (gp * lA + (1 - gp) * lN)
    r = s - gp
    stA, stN = ex.step(belA, x_t), ex.step(belN, x_t)
    lf = np.log(f)
    singles = [(i,) for i in range(ex.K)]
    eta_t = s[:, None] * stA + (1 - s[:, None]) * stN
    G = np.maximum(ex.table(eta_t), 1e-300)
    first_order = centre(np.log(ex.predict(ipf(G, ex.shape, singles))) - lf, f)
    out = {"g": g, "g_prev": gp, "r": r, "eta_t": eta_t, "first order": first_order, "proxies": {}}
    for name, nv in PROXIES.items():
        cols = [g] if nv == 1 else [g, gp]
        rhat = conditional_mean(r, cols, N_BINS[nv])
        sh = np.clip(gp + rhat, 0.0, 1.0)
        Gp = np.maximum(ex.table(sh[:, None] * stA + (1 - sh[:, None]) * stN), 1e-300)
        u_proxy = centre(np.log(ex.predict(ipf(Gp, ex.shape, singles))) - lf, f)
        out["proxies"][name] = {"proxy": u_proxy, "resid": first_order - u_proxy,
                                "eta2": float(1 - ((r - rhat) ** 2).mean() / max(r.var(), 1e-300))}
    return out


# ---------------------------------------------------------------------------
# Log-linear (ANOVA) bases and per-row probe targets
# ---------------------------------------------------------------------------

def anova_basis(shape) -> dict[int, tuple[np.ndarray, list[tuple]]]:
    """Orthonormal bases of the ANOVA subspaces of log tables over `shape` (C-order cells):
    {order k: (basis (cells, d_k), labels)}, labels[j] = the factors of column j's interaction."""
    def helmert(n):
        q, _ = np.linalg.qr((np.eye(n) - 1.0 / n)[:, : n - 1])
        return q
    Q = [helmert(n) for n in shape]
    u = [np.full((n, 1), 1 / np.sqrt(n)) for n in shape]
    out = {k: ([], []) for k in range(len(shape) + 1)}
    for A in itertools.product([0, 1], repeat=len(shape)):
        M = np.ones((1, 1))
        for i, inA in enumerate(A):
            M = np.kron(M, Q[i] if inA else u[i])
        S = tuple(i for i, x in enumerate(A) if x)
        out[len(S)][0].append(M)
        out[len(S)][1].extend([S] * M.shape[1])
    return {k: (np.concatenate(m, 1), lab) for k, (m, lab) in out.items()}


def factored_beliefs(ex: Exact, inputs: np.ndarray, targets: np.ndarray, bos: bool) -> np.ndarray:
    """The factored (Boyen-Koller) filter's beliefs aligned with the eval set's input positions:
    (n, L, d), entry p = after the tokens seen at input position p (as bsg.beliefs aligns beliefs)."""
    L = inputs.shape[1]
    tokens = targets if bos else np.concatenate([inputs, targets[:, -1:]], 1)
    return ex.factored(tokens)[:, 0 if bos else 1:][:, :L]


NOISE_TARGETS = ["g", "logit_g", "g_prev", "r", "logit_r", "shift"]
ORDER1_TARGETS = ["ls1", "marg1", "corr1"]


def probe_targets(ex: Exact, beliefs, inputs, fact, seq, pos, noise: bool, loglinear: bool):
    """Per-row probe targets at rows (seq, pos) with pos >= MIN_T. beliefs, fact: (n, L, d) exact
    and factored-filter beliefs; inputs (n, L) the tokens seen at each position (row_quantities'
    alignment). Returns (targets {name: (rows, k)}, column groups {name: (target, columns)}, checks).
      noise      g, logit_g, g_prev, r, logit_r, shift (needs eps > 0), and corr1
      loglinear  ls1, ls2 (least-squares log-linear coordinates of order 1, 2), marg1 (order-1
                 coordinates of log(product of the exact marginals)); groups ls1:f<i>, ls2:<pair type>"""
    if (pos < MIN_T).any():
        raise ValueError(f"probe targets need rows with at least {MIN_T} tokens seen")
    T, _, checks = row_quantities(ex, beliefs[seq, pos - 2], beliefs[seq, pos - 1], beliefs[seq, pos],
                                  inputs[seq, pos - 1], inputs[seq, pos], fact[seq, pos])
    out, groups = {}, {}
    if noise:
        out.update({k: T[k] for k in NOISE_TARGETS})
        out["corr1"] = T["corr1"]
    if loglinear:
        B = anova_basis(ex.shape)
        Lg = np.log(np.maximum(ex.table(beliefs[seq, pos]), 1e-300))
        out["ls1"] = Lg @ B[1][0]
        out["marg1"] = T["marg1"]
        for i in range(ex.K):
            groups[f"ls1:f{i}"] = ("ls1", [j for j, S in enumerate(B[1][1]) if S == (i,)])
        if ex.K >= 2:
            out["ls2"] = Lg @ B[2][0]
            for kind, pairs in pair_types(ex.hmm).items():
                groups[f"ls2:{kind}"] = ("ls2", [j for j, S in enumerate(B[2][1]) if S in pairs])
    return out, groups, checks


def fit_from_sums(gram: np.ndarray, h: np.ndarray, dd: float, idx: list[int], bayes: int):
    """FisherFit from streamed sums: gram[i, j] = <u_i, u_j>, h[i] = <u_i, delta>, dd = <delta, delta>
    (row means). Least squares of delta on the directions idx. Returns (coefficients, Bayes's own
    coefficients beta, resid = 1/2 |delta - sum c u|^2)."""
    Gs = gram[np.ix_(idx, idx)]
    c = np.linalg.lstsq(Gs, h[idx], rcond=None)[0]
    beta = np.linalg.lstsq(Gs, gram[idx, bayes], rcond=None)[0]
    return c, beta, 0.5 * max(dd - float(c @ h[idx]), 0.0)
