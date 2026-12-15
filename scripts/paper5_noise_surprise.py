"""Does the model track whether recent tokens were noise? (Probes over checkpoints, plus a model-free check.)

    python scripts/paper5_noise_surprise.py --exact                 # model-free check, CPU (docs/5-factor/0.5)
    python scripts/paper5_noise_surprise.py --exact docs/5-factor/escape/1M+2B --seqs 1000
    python scripts/paper5_noise_surprise.py                         # probes: every run exported to docs/5-factor
    python scripts/paper5_noise_surprise.py runs/paper5_noise/eps0.5
    python scripts/paper5_noise_surprise.py RUN --plot-only

The noisy channel is a mixture: with probability a the true token is kept ("genuine"), otherwise it
is redrawn (Eq. 33: uniformly from all V tokens, p' = a p + b with b = (1 - a)/V; skewed noise:
from q). So Bayes's update on token x_t splits into a genuine branch, a * eta T[x_t] (every factor
moves), and a noise branch, b_x * eta T_net (no factor learns anything). Per row (position t, having
seen t tokens) the exact filter gives

  g        P(token t genuine | x_1..t): needs all factors' predictions of x_t. The two readings of
           x_t leave a covariance g (1 - g) d_i d_j^T between factors i and j (d = a factor's marginal
           in the genuine minus the noise reading): the pair parts of the step from `factored` to
           Bayes (scripts/paper5_fisher_split.py).
  g_prev   the same for token t-1, as known at t-1.
  r        P(token t-1 genuine | x_1..t) - g_prev: how much x_t revises whether x_t-1 was noise.
           Factors that learn from x_t that x_t-1 was genuine pull the others towards their genuine
           reading of x_t-1; the factored filter, which kept no correlations, cannot. This is the
           first-order part (the corrected marginals), see scripts/paper5_memory_depth.py.
  logit_g, logit_r   the same on the log-odds scale (logit of the revised value minus logit g_prev)
  shift    r d_i for every factor i (d from the two readings of x_t-1): the revision's shift of the
           marginals at t-1, concatenated over factors
  corr1    order-1 log-linear coordinates of log(product of the exact marginals) minus those of the
           factored filter's: the corrected marginals themselves
  marg1    order-1 coordinates of log(product of the exact marginals) (pm1 of the log-linear probes)

--exact (no model, numpy only): rebuilds the run's process, samples --seqs sequences of the run's
context length, and asks whether these variables carry the exact parts row by row: for each part of the step to Bayes (fisher_split's
first order and pair types), the Spearman correlation of its per-row size (1/2 sum_x f u^2) with |r|,
|shift|^2, g (1 - g), |cov|^2 = (g (1 - g))^2 sum_{i<j} |d_i|^2 |d_j|^2 (the size of the covariance
x_t leaves) and g_prev (1 - g_prev), and the share of its total size in the 20% of rows where the
variable is largest. Writes noise_surprise_exact.json into the given folder.

Probes (GPU, weight checkpoints): at every checkpoint and member, affine probes from the residual
stream to the targets above, on rows with t >= 2, R^2 on held-out rows. Results:
<run>/noise_surprise.csv (step, member, layer, metric, target, value) and noise_surprise.png (with the
fisher_split fractions next to them when <run>/fisher_split.csv exists), and noise_surprise_kl.png
(the KL to each reference predictor from metrics.csv above the R^2 of g, g_prev, marg1 and corr1, on
one step axis), copied to the run's docs folder. Prediction: g is readable about when the pair parts are taken, r and shift only when the
first-order part is. If r is readable early and the first-order part still comes late, the bottleneck is applying
the revision, not computing it.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bsg.processes import build_process, noise_distribution  # noqa: E402
from paper5_loglinear_probes import docs_index, run_name  # noqa: E402

try:  # torch only for the probes; --exact, --plot-only and --export-only work without it
    import torch

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.beliefs import TorchProcess, make_eval_set  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_loglinear_probes import activations  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "layer", "metric", "target", "value"]
OUTPUTS = ["noise_surprise.csv", "noise_surprise.png", "noise_surprise_kl.png"]
TARGETS = ["g", "logit_g", "g_prev", "r", "logit_r", "shift", "corr1", "marg1"]
MIN_T = 2  # r needs two seen tokens


# ---------------------------------------------------------------------------
# Exact quantities (numpy, float64)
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
# Model-free check
# ---------------------------------------------------------------------------

def _ranks(v: np.ndarray) -> np.ndarray:
    r = np.empty(len(v))
    r[np.argsort(v, kind="mergesort")] = np.arange(len(v))
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def exact_check(folder: Path, n_seq: int, n_rows: int, seed: int = 0) -> dict:
    from paper5_fisher_split import parts, references

    cfg = yaml.safe_load(open(folder / "config.yaml"))
    ex = Exact(cfg["process"])
    ctx = int(cfg["data"]["ctx_len"])
    rng = np.random.default_rng(seed)
    tokens, beliefs = ex.sample(n_seq, ctx - 1, rng)  # positions see 0..ctx-1 tokens, as with BOS
    fact = ex.factored(tokens)
    n, L1 = beliefs.shape[:2]
    flat = np.array([(i, t) for i in range(n) for t in range(MIN_T, L1)])
    flat = flat[rng.permutation(len(flat))[:n_rows]]
    i, t = flat[:, 0], flat[:, 1]
    T, sizes, checks = row_quantities(ex, beliefs[i, t - 2], beliefs[i, t - 1], beliefs[i, t],
                                      tokens[i, t - 2], tokens[i, t - 1], fact[i, t])
    check(checks)
    G = np.maximum(ex.table(beliefs[i, t]), 1e-300)
    f = np.maximum(ex.predict(ex.table(fact[i, t])), 1e-300)
    b = np.maximum(ex.predict(G), 1e-300)
    P = parts(G, f, b, ex.shape, ex.hmm, lambda Q: ex.predict(Q))
    _, refs = references(P, f, b)
    size = {m: 0.5 * (f * u * u).sum(1) for m, u in P.items()}
    g, gp, r = T["g"][:, 0], T["g_prev"][:, 0], T["r"][:, 0]
    variables = {"|r|": np.abs(r), "|shift|^2": sizes["|shift|^2"], "g(1-g)": g * (1 - g),
                 "|cov|^2": sizes["|cov|^2"], "g_prev(1-g_prev)": gp * (1 - gp)}
    out = {"folder": str(folder), "process": cfg["name"], "rows": int(len(f)), "sequences": n_seq,
           "positions (tokens seen)": sorted(set(t.tolist())), "checks": checks, "gap": refs["gap"],
           "share of gap": {m: float(size[m].mean() / refs["gap"]) for m in P},
           "mean g": float(g.mean()), "mean |r|": float(np.abs(r).mean()),
           "spearman": {}, "top20_share": {}}
    for m in P:
        out["spearman"][m] = {k: spearman(size[m], v) for k, v in variables.items()}
        out["top20_share"][m] = {}
        for k, v in variables.items():
            top = v >= np.quantile(v, 0.8)
            out["top20_share"][m][k] = float(size[m][top].sum() / size[m].sum())
    with open(folder / "noise_surprise_exact.json", "w") as fh:
        json.dump(out, fh, indent=1)
    names = list(variables)
    print(f"{folder}: {len(f)} rows; mean g {out['mean g']:.3f}, mean |r| {out['mean |r|']:.3f}; checks "
          + ", ".join(f"{k} {v:.1e}" for k, v in checks.items()))
    print(f"{'part':>12} {'share':>6}  " + "".join(f"{'rho ' + k:>22}" for k in names) + "   |"
          + "".join(f"{'top-20% ' + k:>26}" for k in names))
    for m in P:
        print(f"{m:>12} {out['share of gap'][m]:6.2f}  " + "".join(f"{out['spearman'][m][k]:22.2f}" for k in names)
              + "   |" + "".join(f"{out['top20_share'][m][k]:26.2f}" for k in names))
    print(f"wrote {folder / 'noise_surprise_exact.json'}")
    return out


# ---------------------------------------------------------------------------
# Probes over checkpoints
# ---------------------------------------------------------------------------

@torch.no_grad() if torch is not None else (lambda f: f)
def build(cfg: dict, device, n_rows: int):
    """The run's eval set, sampled rows with >= MIN_T tokens seen, and their targets (torch)."""
    tp = TorchProcess(build_process(cfg["process"]), device)
    dc, ec = cfg["data"], cfg["eval"]
    bos, ctx = bool(dc["bos"]), int(dc["ctx_len"])
    ev = make_eval_set(tp, int(ec["n_sequences"]), ctx, bos, seed=cfg["seed"] + 20_000)
    ex = Exact(cfg["process"])
    n, L = ev.inputs.shape
    pos = np.arange(n * L) % L
    ok = np.nonzero(pos >= MIN_T)[0]
    rows = ok[np.random.default_rng(cfg["seed"]).permutation(len(ok))[:n_rows]]
    seq, p = rows // L, rows % L
    inputs = ev.inputs.cpu().numpy()
    beliefs = ev.beliefs.cpu().numpy()
    # the last token seen at input position p is inputs[:, p] (with or without BOS); beliefs are aligned
    tokens = ev.targets.cpu().numpy() if bos else np.concatenate([inputs, ev.targets[:, -1:].cpu().numpy()], 1)
    fact = ex.factored(tokens)[:, 0 if bos else 1:][:, :L]
    T, _, checks = row_quantities(ex, beliefs[seq, p - 2], beliefs[seq, p - 1], beliefs[seq, p],
                                  inputs[seq, p - 1], inputs[seq, p], fact[seq, p])
    f = ex.predict(ex.table(fact[seq, p]))
    checks["factored filter vs `factored`"] = float(np.abs(f - ev.refs["factored"][torch.as_tensor(seq, device=ev.inputs.device),
                                                                     torch.as_tensor(p, device=ev.inputs.device)].cpu().numpy()).max())
    check(checks)
    T = {k: torch.tensor(v, dtype=torch.float64, device=device) for k, v in T.items()}
    return ev, ex, torch.tensor(rows, device=device), T, checks


def process_run(run: Path, device, layers, n_rows: int, test_frac: float, ridge: float, quiet: bool) -> Path:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    ev, ex, rows, T, checks = build(cfg, device, n_rows)
    if not quiet:
        print(f"{run}: {len(rows)} rows; checks " + ", ".join(f"{k} {v:.1e}" for k, v in checks.items())
              + f"; mean g {float(T['g'].mean()):.3f}, mean |r| {float(T['r'].abs().mean()):.3f}", flush=True)
    R = len(rows)
    n_tr = int(R * (1 - test_frac))
    tr, te = slice(0, n_tr), slice(n_tr, R)
    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    tc = cfg["train"]
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), ex.V + int(cfg["data"]["bos"]), ex.V,
                                int(cfg["data"]["ctx_len"]), int(tc["n_seeds"]), seed=cfg["seed"]).to(device).eval()
    out = []
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        acts, _ = activations(model, ev, rows, layers)
        for e in range(model.E):
            for l in layers:
                X = acts[l][e]
                for k in TARGETS:
                    W, b0 = _fit_affine(X[tr], T[k][tr], ridge)
                    out.append(dict(step=step, member=e, layer=l, metric="r2", target=k,
                                    value=_r2(T[k][te], X[te] @ W + b0)))
        if not quiet:
            m = [r for r in out if r["step"] == step and r["layer"] == layers[0]]
            mean = lambda t: np.mean([r["value"] for r in m if r["target"] == t])
            print(f"  step {step:>8,}  [{layers[0]}] R2 " + "  ".join(f"{k} {mean(k):.3f}" for k in TARGETS), flush=True)
    with open(run / "noise_surprise.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "noise_surprise.csv"


# ---------------------------------------------------------------------------
# Plot and export
# ---------------------------------------------------------------------------

STYLE = {"g": ("#f47230", "-", "g: last token genuine?"), "logit_g": ("#f47230", ":", "logit g"),
         "g_prev": ("#b5452f", "-", "g_prev: token before genuine? (as known then)"),
         "r": ("#257de0", "-", "r: revision of the token before by the last"),
         "logit_r": ("#257de0", ":", "logit r"),
         "shift": ("#6c5ce7", "-", "shift: r (m_genuine - m_noise), per factor"), "corr1": ("#00b894", "-", "corr1: corrected marginals (order 1)"),
         "marg1": ("#7f8c8d", "-", "marg1: exact marginals (order 1)")}


def _series(rows, key, target, layer=None):
    d = {}
    for r in rows:
        if r["target"] == target and (layer is None or r.get("layer") == layer):
            d.setdefault(int(r["step"]), []).append(float(r["value"]))
    s = sorted(d)
    return np.maximum(np.array(s), 1), np.array([np.mean(d[k]) for k in s])


def plot(run: Path, layer: str = "final") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(run / "noise_surprise.csv")))
    layers = sorted({r["layer"] for r in rows})
    layer = layer if layer in layers else layers[0]
    split = run / "fisher_split.csv"
    fig, ax = plt.subplots(1, 2 if split.exists() else 1, figsize=(13 if split.exists() else 7, 4.6), squeeze=False)
    a = ax[0][0]
    for k in TARGETS:
        x, y = _series(rows, "value", k, layer)
        if len(x):
            c, ls, lab = STYLE[k]
            a.plot(x, y, color=c, ls=ls, lw=1.8 if ls == "-" else 1.2, label=lab)
    a.set_ylim(-0.05, 1.02)
    a.set_ylabel(f"held-out R² (probe from `{layer}`)")
    a.set_title("is it linearly readable? (rows with ≥ 2 tokens seen)")
    if split.exists():
        from paper5_fisher_split import COLORS, LABELS
        srows = list(csv.DictReader(open(split)))
        b = ax[0][1]
        for k in ["first order", "ghmm-ghmm", "ghmm-hmm", "hmm-hmm"]:
            x, y = _series(srows, "value", f"frac:{k}")
            if len(x):
                b.plot(x, y, color=COLORS[k], lw=1.8, label=LABELS[k])
        b.axhline(0, color="grey", lw=0.6)
        b.axhline(1, color="grey", lw=0.6, ls=":")
        b.set_ylim(-0.6, 1.4)
        b.set_ylabel("fraction of the part taken (fisher_split)")
        b.set_title("is it used? (model output, Fisher metric)")
    for a in ax[0]:
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle(f"{run.name}: does the model track whether recent tokens were noise?", fontsize=10)
    fig.tight_layout()
    path = run / "noise_surprise.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


KL_TARGETS = ["g", "g_prev", "marg1", "corr1"]


def _first_cross(x, y, level=0.5):
    """First step where y reaches level, None if it never does or starts there (no crossing)."""
    hit = np.nonzero(y >= level)[0]
    return x[hit[0]] if len(hit) and hit[0] > 0 else None


def plot_kl(run: Path) -> Path | None:
    """noise_surprise_kl.png: KL to each reference predictor (metrics.csv) above the probe R^2 of
    g, g_prev, marg1 and corr1, on one step axis; dotted verticals where each target's R^2 (final
    layer) first reaches 0.5."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bsg.plot import REF_COLORS, load_metrics, mean_series, series

    if not (run / "metrics.csv").exists():
        return None
    rows = list(csv.DictReader(open(run / "noise_surprise.csv")))
    layers = sorted({r["layer"] for r in rows}, key=lambda s: s != "final")
    mrows = load_metrics(run)
    refs = sorted({r["target"] for r in mrows if r["metric"] == "kl"}, key=lambda k: (k != "bayes", k))
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(8, 7.2), gridspec_kw={"height_ratios": [1, 1]})
    n_max = max((len(mean_series(series(mrows, "kl", "", k))[0]) for k in refs), default=0)
    for k in refs:
        st, vals = mean_series(series(mrows, "kl", "", k))
        c = REF_COLORS.get(k, None)
        lab = "Bayes (excess loss)" if k == "bayes" else k
        if len(st) < n_max / 2:  # references added after training exist only at weight checkpoints
            a.plot(np.maximum(st, 1), vals.mean(0), ls="none", marker="o", ms=3, mew=0, color=c,
                   label=f"{lab} (weight checkpoints)", zorder=3)
        else:
            a.plot(np.maximum(st, 1), vals.mean(0), color=c, lw=2.2 if k == "bayes" else 1.6, label=lab)
    a.set_yscale("log")
    a.set_ylabel("KL(reference || model)  [nats/token]")
    a.set_title("distance to each reference predictor (low = the model predicts like it)", fontsize=9)
    for k in KL_TARGETS:
        c, _, lab = STYLE[k]
        for layer in layers:
            x, y = _series(rows, "value", k, layer)
            if not len(x):
                continue
            final = layer == layers[0]
            b.plot(x, y, color=c, ls="-" if final else "--", lw=1.8 if final else 1.1,
                   label=f"{lab}  [{layer}]")
            s = _first_cross(x, y) if final else None
            if s is not None:
                for ax_ in (a, b):
                    ax_.axvline(s, color=c, ls=":", lw=1.1, alpha=0.9)
    b.axhline(0.5, color="grey", lw=0.6)
    b.set_ylim(-0.05, 1.02)
    b.set_ylabel("held-out R² of the affine probe")
    b.set_title(f"is it linearly readable? solid: `{layers[0]}` layer"
                + (f", dashed: `{layers[1]}`" if len(layers) > 1 else "")
                + f"; dotted verticals: `{layers[0]}` R² first ≥ 0.5", fontsize=9)
    b.set_xlabel("training step")
    for ax_ in (a, b):
        ax_.set_xscale("log")
        ax_.grid(alpha=0.3)
        ax_.legend(fontsize=7, loc="best")
    fig.suptitle(f"{run.name}: when the model moves between references, and what it can read", fontsize=10)
    fig.tight_layout()
    path = run / "noise_surprise_kl.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def export(run: Path, index: dict[str, Path]) -> Path | None:
    name = run_name(run)
    dest = index.get(name) if name else None
    if dest is None:
        print(f"{run}: no docs folder with run name {name!r}; results stay in the run folder")
        return None
    n = 0
    for f in OUTPUTS:
        if (run / f).exists():
            shutil.copy2(run / f, dest / f)
            n += 1
    print(f"{run}: exported {n} files -> {dest}", flush=True)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, or folders to search for runs "
                                            "(default: every run exported to --docs)")
    ap.add_argument("--exact", nargs="?", const=str(ROOT / "docs" / "5-factor" / "0.5"), default=None,
                    metavar="FOLDER", help="model-free check for the run whose config.yaml is in FOLDER "
                                           "(default docs/5-factor/0.5); writes noise_surprise_exact.json there")
    ap.add_argument("--seqs", type=int, default=1500, help="sequences for --exact")
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"),
                    help="where exported runs live (searched recursively)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="out_dir of the training runs")
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--export-only", action="store_true", help="only copy existing results to the docs folders")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--layers", default="final,concat")
    ap.add_argument("--rows", type=int, default=20_000, help="(sequence, position) rows")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.exact:
        exact_check(Path(a.exact), a.seqs, a.rows)
        return
    layers = [s_.strip() for s_ in a.layers.split(",") if s_.strip()]
    index = docs_index(Path(a.docs)) if Path(a.docs).is_dir() else {}
    if a.runs:
        runs = []
        for p in map(Path, a.runs):
            runs += [p] if (p / "config.yaml").exists() else sorted(c.parent for c in p.rglob("config.yaml"))
    else:
        runs = [Path(a.runs_root) / name for name in index]
        print(f"{len(runs)} exported runs under {a.docs}")
    device = None
    for run in runs:
        try:
            if not (run / "config.yaml").exists():
                print(f"{run}: not found, skipped")
                continue
            if not (a.export_only or a.plot_only):
                if (run / "noise_surprise.csv").exists() and not a.force:
                    print(f"{run}: already done (--force recomputes)")
                elif not (run / "checkpoints").is_dir():
                    print(f"{run}: no checkpoints, skipped")
                    continue
                elif not float(yaml.safe_load(open(run / "config.yaml"))["process"].get("noise", 0) or 0):
                    print(f"{run}: no noise, nothing to track; skipped")
                    continue
                else:
                    if torch is None:
                        raise ImportError("computing needs torch (plotting and export do not)")
                    if device is None:
                        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                    process_run(run, device, layers, a.rows, a.test_frac, a.ridge, a.quiet)
            if (run / "noise_surprise.csv").exists():
                if not a.export_only:
                    print(f"{run}: wrote {plot(run, layers[0])}", flush=True)
                    p = plot_kl(run)
                    if p:
                        print(f"{run}: wrote {p}", flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
