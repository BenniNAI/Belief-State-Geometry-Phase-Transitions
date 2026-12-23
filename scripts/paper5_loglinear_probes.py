"""Probe saved checkpoints for the log-linear (ANOVA) terms of the joint belief.

    python scripts/paper5_loglinear_probes.py                     # every run exported to docs/5-factor
    python scripts/paper5_loglinear_probes.py runs/paper5_noise/eps0.5      # one run
    python scripts/paper5_loglinear_probes.py runs/paper5_noise             # every run below a folder
    python scripts/paper5_loglinear_probes.py --export-only       # only copy finished results to docs
    python scripts/paper5_loglinear_probes.py RUN --plot-only     # redraw from the CSV

Without run arguments it takes every exported run under --docs (default docs/5-factor): each docs
folder's config.yaml records the run's name, i.e. its path below the run's out_dir (runs/). Runs
that already have loglinear_probes.csv are skipped (restartable; --force recomputes).

Export: after each run, loglinear_probes.csv, loglinear_refs.json and loglinear_probes.png are
copied to the docs folder whose config.yaml has the same run name (searched below --docs; --no-export
keeps them in the run folder only).

For a run of an uncoupled product process (optionally behind the Eq. 33 noisy channel, uniform or
with skewed replacement tokens, process.noise_dist) with weight
checkpoints (checkpoints/step_*.pt), this rebuilds the run's evaluation set, turns every exact belief
into a positive table over the factors (HMM factors: hidden state; GHMM factors such as Bloch Walks:
their next sub-token, which carries the same information), and splits log(table) into ANOVA terms
of order 1..K (orthonormal sum-to-zero bases; see scripts/paper5_loglinear.py). Then, at every
weight checkpoint and for every member, it fits affine probes from the residual stream to

  ls1..lsK   least-squares log-linear coordinates of order k (the "exact truncation" terms)
  pm1        order-1 coordinates of log(product of the true factor marginals)  (KL-optimal order 1)
  me12       order-1+2 coordinates of log(max-entropy table with the true pairwise marginals)
             (KL-optimal order <= 2)

and reports, on held-out rows:

  r2         per target, pooled over its coordinates (basis-invariant); order 1 also per factor
             and order 2 also per pair type (hmm-hmm, hmm-ghmm, ghmm-ghmm)
  kl         KL(bayes || .) in nats per joint token for: the model itself; tables rebuilt from probed
             coordinates (ls1, ls12, pm1, me12); and two swaps (true ls1 + probed ls2, probed ls1 +
             true ls2) that say which order limits the pairwise readout

Exact (unprobed) versions of the same predictors go to loglinear_refs.json. Results: <run>/loglinear_probes.csv
(long format: step, member, layer, metric, target, value) and <run>/loglinear_probes.png.
Layers: `final` (residual before the final LayerNorm, as in the notes), `final_ln` (after it, what
the unembedding sees) and `concat` (all layers).

The eval set is rebuilt with the run's seed; on the same kind of device as training (CUDA) it is the
same set the run evaluated on. GPU memory: about that of one evaluation in training.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.labels import run_label  # noqa: E402
from bsg.exact import anova_basis  # noqa: E402

try:  # torch only for computing; --plot-only and --export-only work without it
    import torch

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.beliefs import TorchProcess, make_eval_set  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from bsg.processes import build_process, noise_distribution  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "layer", "metric", "target", "value"]


# ---------------------------------------------------------------------------
# Tables and log-linear bases
# ---------------------------------------------------------------------------

class TableMap:
    """Exact joint belief (243-dim etc.) -> positive table over factors, and table -> joint
    next-token distribution (through the noisy channel), for an uncoupled product process."""

    def __init__(self, cfg: dict, device):
        spec = cfg["process"]
        if spec.get("type") != "product" or spec.get("couplings"):
            raise ValueError("needs an uncoupled product process")
        self.factors = [build_process(f) for f in spec["factors"]]
        self.K = len(self.factors)
        self.hmm = [f.is_hmm for f in self.factors]
        self.dims = [f.n_states for f in self.factors]
        self.vocab = [f.vocab_size for f in self.factors]
        self.shape = tuple(d if h else v for d, h, v in zip(self.dims, self.hmm, self.vocab))
        self.V = int(np.prod(self.vocab))
        eps = float(spec.get("noise", 0.0) or 0.0)
        f64 = torch.float64
        # noisy channel: p' = a p + b. Eq. 33 (uniform *other* token): a = 1 - eps - eps/(V-1),
        # b = eps/(V-1). Skewed replacement (process.noise_dist = q, redrawn from q whatever the
        # true token): a = 1 - eps, b = eps q (a vector over joint tokens)
        if eps > 0 and spec.get("noise_dist") is not None:
            q = noise_distribution(spec["noise_dist"], self.V)
            self.a, self.b = 1.0 - eps, eps * torch.tensor(q, dtype=f64, device=device)
        else:
            self.a, self.b = 1.0 - eps - eps / (self.V - 1), eps / (self.V - 1)
        # E[s, z] = P(sub-token z | state s)
        self.E = [torch.tensor(f.T.sum(axis=2).T, dtype=f64, device=device) for f in self.factors]
        L = "abcdefgh"[: self.K]
        U = "ABCDEFGH"[: self.K]
        tab = "".join(L[i] if self.hmm[i] else U[i] for i in range(self.K))
        # belief -> table: contract each GHMM factor's state with its emission matrix
        g = [i for i in range(self.K) if not self.hmm[i]]
        self._to_table = ",".join([f"n{L}"] + [f"{L[i]}{U[i]}" for i in g]) + f"->n{tab}"
        self._to_table_ops = [self.E[i] for i in g]
        # table -> clean joint token distribution: contract each HMM factor's state; joint token
        # index has factor 1 least significant, so the output axes run from factor K to factor 1
        h = [i for i in range(self.K) if self.hmm[i]]
        self._predict = ",".join([f"n{tab}"] + [f"{L[i]}{U[i]}" for i in h]) + "->n" + U[::-1]
        self._predict_ops = [self.E[i] for i in h]

    def table(self, beliefs: torch.Tensor) -> torch.Tensor:
        eta = beliefs.reshape(-1, *self.dims)
        return torch.einsum(self._to_table, eta, *self._to_table_ops).reshape(len(eta), -1)

    def predict(self, Q: torch.Tensor) -> torch.Tensor:
        clean = torch.einsum(self._predict, Q.reshape(-1, *self.shape), *self._predict_ops)
        return self.a * clean.reshape(len(Q), self.V) + self.b


def anova_bases(shape, device):
    """Orthonormal bases of the ANOVA subspaces: {order k: (basis (n_cells, d_k), labels)}, where
    labels[j] is the tuple of factors whose interaction column j belongs to (bsg.exact.anova_basis)."""
    return {k: (torch.tensor(M, dtype=torch.float64, device=device), lab)
            for k, (M, lab) in anova_basis(shape).items()}


def ipf_pairwise(G: torch.Tensor, shape, iters: int = 500, tol: float = 1e-11):
    """Max-entropy table with the pairwise marginals of G (iterative proportional fitting)."""
    K = len(shape)
    if K <= 2:  # the pairwise marginals are the whole table (and torch.sum over dim=() sums everything)
        return G.clone()
    Gs = G.reshape(-1, *shape)
    Q = torch.full_like(Gs, 1.0 / G.shape[1])
    pairs = list(itertools.combinations(range(K), 2))
    axes = {p: tuple(k + 1 for k in range(K) if k not in p) for p in pairs}
    tgt = {p: Gs.sum(axes[p], keepdim=True) for p in pairs}
    for _ in range(iters):
        worst = 0.0
        for p in pairs:
            r = tgt[p] / Q.sum(axes[p], keepdim=True).clamp_min(1e-300)
            worst = max(worst, float((r - 1).abs().max()))
            Q = Q * r
        if worst < tol:
            break
    return Q.reshape(G.shape)


def from_log(R: torch.Tensor) -> torch.Tensor:
    return torch.softmax(R, -1)


def kl_rows(P: torch.Tensor, Q: torch.Tensor) -> float:
    return float((torch.xlogy(P, P) - P * torch.log(Q.clamp_min(1e-300))).sum(-1).mean())


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def load_run(run: Path, device, n_rows: int):
    cfg = yaml.safe_load(open(run / "config.yaml"))
    tp = TorchProcess(build_process(cfg["process"]), device)
    dc, ec = cfg["data"], cfg["eval"]
    bos, ctx = bool(dc["bos"]), int(dc["ctx_len"])
    ev = make_eval_set(tp, int(ec["n_sequences"]), ctx, bos, seed=cfg["seed"] + 20_000)
    tm = TableMap(cfg, device)
    n, L = ev.inputs.shape
    total = n * L
    R = min(n_rows, total)
    rows = torch.randperm(total, generator=torch.Generator().manual_seed(cfg["seed"]))[:R].to(device)
    G = tm.table(ev.beliefs.reshape(total, -1)[rows]).clamp_min(1e-300)
    P = ev.refs["bayes"].reshape(total, -1)[rows]
    err = float((tm.predict(G) - P).abs().max())
    if err > 1e-8:
        raise RuntimeError(f"table -> prediction does not reproduce Bayes (max error {err:.1e})")
    return cfg, ev, tm, rows, G, P


def targets_and_refs(tm: TableMap, G: torch.Tensor, P: torch.Tensor, te: slice):
    B = anova_bases(tm.shape, G.device)
    K = tm.K
    Lg = torch.log(G)
    T = {f"ls{k}": Lg @ B[k][0] for k in range(1, K + 1)}
    Gs = G.reshape(-1, *tm.shape)
    marg = [Gs.sum(tuple(j + 1 for j in range(K) if j != i)) for i in range(K)]
    prod = marg[0]
    for m in marg[1:]:
        prod = (prod.unsqueeze(-1) * m.unsqueeze(-2)).flatten(1)
    Q2 = ipf_pairwise(G, tm.shape)
    B1, B2 = B[1][0], B[2][0]
    T["pm1"] = torch.log(prod) @ B1
    T["me12"] = torch.log(Q2) @ torch.cat([B1, B2], 1)

    def tables(c):  # coordinates -> tables, per readout name
        return {
            "ls1": from_log(c["ls1"] @ B1.T),
            "ls12": from_log(c["ls1"] @ B1.T + c["ls2"] @ B2.T),
            "pm1": from_log(c["pm1"] @ B1.T),
            "me12": from_log(c["me12"] @ torch.cat([B1, B2], 1).T),
        }
    Pt = P[te]
    exact = {k: T[k][te] for k in T}
    refs = {k: kl_rows(Pt, tm.predict(v)) for k, v in tables(exact).items()}
    refs["product of marginals (direct)"] = kl_rows(Pt, tm.predict(prod[te]))
    refs["max-ent pairwise (direct)"] = kl_rows(Pt, tm.predict(Q2[te]))
    var = {f"ls{k}": float(((T[f'ls{k}'] - T[f'ls{k}'].mean(0)) ** 2).sum()) for k in range(1, K + 1)}
    tot = sum(var.values())
    refs["log-variance share by order"] = {k: v / tot for k, v in var.items()}
    return B, T, tables, refs


def groups_for(B, tm: TableMap):
    """Column groups for per-factor (order 1) and per-pair-type (order 2) R^2."""
    out = {}
    lab1 = B[1][1]
    for i in range(tm.K):
        out[f"ls1:f{i}"] = ("ls1", [j for j, S in enumerate(lab1) if S == (i,)])
    lab2 = B[2][1]
    kinds = {}
    for j, (p, q) in enumerate(lab2):
        kind = "-".join(sorted(("hmm" if tm.hmm[x] else "ghmm") for x in (p, q)))
        kinds.setdefault(kind, []).append(j)
    for kind, cols in kinds.items():
        out[f"ls2:{kind}"] = ("ls2", cols)
    return out


def activations(model, ev, rows, layers, chunk: int = 256):
    """Residual-stream features at the probe rows: {layer: (E, R, D')} float64."""
    with torch.no_grad():
        n, L = ev.inputs.shape
        E = model.E
        acc = {l: None for l in layers}
        logp_rows = None
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            mask = (rows >= a * L) & (rows < b * L)
            if not mask.any():
                continue
            logits, resid = model(ev.inputs[a:b].unsqueeze(0).expand(E, -1, -1), return_resid=True)
            pos = mask.nonzero().squeeze(1)
            local = rows[mask] - a * L
            feats = {}
            for l in layers:
                if l == "final":
                    h = resid[-1]
                elif l == "final_ln":
                    h = model._norm(resid[-1], getattr(model, "lnf_w", None), getattr(model, "lnf_b", None))
                elif l == "concat":
                    h = torch.cat(resid, -1)
                else:
                    h = resid[int(l)]
                feats[l] = h.reshape(E, -1, h.shape[-1])[:, local].double()
            lp = torch.log_softmax(logits.double(), -1).reshape(E, -1, logits.shape[-1])[:, local]
            for l in layers:
                if acc[l] is None:
                    acc[l] = torch.empty(E, len(rows), feats[l].shape[-1], dtype=torch.float64, device=rows.device)
                acc[l][:, pos] = feats[l]
            if logp_rows is None:
                logp_rows = torch.empty(E, len(rows), logits.shape[-1], dtype=torch.float64, device=rows.device)
            logp_rows[:, pos] = lp
        return acc, logp_rows


def process_run(run: Path, device, layers, n_rows: int, test_frac: float, ridge: float, quiet: bool):
    cfg, ev, tm, rows, G, P = load_run(run, device, n_rows)
    R = len(rows)
    n_tr = int(R * (1 - test_frac))
    tr, te = slice(0, n_tr), slice(n_tr, R)
    B, T, tables, refs = targets_and_refs(tm, G, P, te)
    refs["shape"] = list(tm.shape)
    refs["rows"] = {"train": n_tr, "test": R - n_tr}
    with open(run / "loglinear_refs.json", "w") as f:
        json.dump(refs, f, indent=1)
    if not quiet:
        print(f"{run}: table {tm.shape}, exact refs " + ", ".join(
            f"{k} {v:.2e}" for k, v in refs.items() if isinstance(v, float)), flush=True)

    names = list(T)
    Y = torch.cat([T[k] for k in names], 1)
    splits, off = {}, 0
    for k in names:
        splits[k] = slice(off, off + T[k].shape[1])
        off += T[k].shape[1]
    groups = groups_for(B, tm)
    Pt = P[te]

    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    tc = cfg["train"]
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tm.V + int(cfg["data"]["bos"]), tm.V,
                                int(cfg["data"]["ctx_len"]), int(tc["n_seeds"]), seed=cfg["seed"]).to(device).eval()
    out_rows = []
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        acts, logp = activations(model, ev, rows, layers)
        for e in range(model.E):
            out_rows.append(dict(step=step, member=e, layer="", metric="kl", target="model",
                                 value=float((torch.xlogy(Pt, Pt) - Pt * logp[e, te]).sum(-1).mean())))
            for l in layers:
                X = acts[l][e]
                W, b0 = _fit_affine(X[tr], Y[tr], ridge)
                Yh = X[te] @ W + b0
                for k in names:
                    out_rows.append(dict(step=step, member=e, layer=l, metric="r2", target=k,
                                         value=_r2(Y[te, splits[k]], Yh[:, splits[k]])))
                for g, (k, cols) in groups.items():
                    c = torch.tensor(cols, device=Y.device) + splits[k].start
                    out_rows.append(dict(step=step, member=e, layer=l, metric="r2", target=g,
                                         value=_r2(Y[te][:, c], Yh[:, c])))
                probed = {k: Yh[:, splits[k]] for k in names}
                for k, Q in tables(probed).items():
                    out_rows.append(dict(step=step, member=e, layer=l, metric="kl", target=f"readout_{k}",
                                         value=kl_rows(Pt, tm.predict(Q))))
                true = {k: T[k][te] for k in names}
                sw = {"swap_true1_probed2": {**true, "ls2": probed["ls2"]},
                      "swap_probed1_true2": {**true, "ls1": probed["ls1"]}}
                for name, c in sw.items():
                    out_rows.append(dict(step=step, member=e, layer=l, metric="kl", target=name,
                                         value=kl_rows(Pt, tm.predict(tables(c)["ls12"]))))
        if not quiet:
            fl = layers[0]
            m = [r for r in out_rows if r["step"] == step]
            get = lambda met, t, lay: np.mean([r["value"] for r in m if r["metric"] == met
                                               and r["target"] == t and r["layer"] == lay])
            print(f"  step {step:>8,}  KL model {get('kl', 'model', ''):.2e}  [{fl}] R2 ls1 "
                  f"{get('r2', 'ls1', fl):.3f} ls2 {get('r2', 'ls2', fl):.3f}  readout ls12 "
                  f"{get('kl', 'readout_ls12', fl):.2e} me12 {get('kl', 'readout_me12', fl):.2e}", flush=True)
    with open(run / "loglinear_probes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    return run / "loglinear_probes.csv"


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

FACTOR_KINDS = {"mess3": "Mess3", "bloch": "Bloch"}
PAIR_KINDS = {"hmm": "Mess3", "ghmm": "Bloch"}  # in these processes the HMM factors are Mess3, the GHMMs Bloch Walks


def group_labels(run: Path) -> dict[str, str]:
    """Legend names of the per-factor and per-pair-type targets: ls1:f3 -> 'order 1: Bloch 1',
    ls2:ghmm-hmm -> 'order 2: Mess3-Bloch'. Empty (raw target names) without factor names."""
    p = run / "process.json"
    names = json.load(open(p))["structure"].get("factor_names") or [] if p.exists() else []
    kinds = [n.split("(")[0] for n in names]
    if not kinds or not set(kinds) <= set(FACTOR_KINDS):
        return {}
    out, count = {}, {}
    for i, k in enumerate(kinds):
        count[k] = count.get(k, 0) + 1
        out[f"ls1:f{i}"] = f"order 1: {FACTOR_KINDS[k]} {count[k]}"
    order = list(PAIR_KINDS)  # Mess3 first, as the README writes the pairs
    for a in order:
        for b in order:
            pair = sorted([PAIR_KINDS[a], PAIR_KINDS[b]], key=lambda s: s != "Mess3")
            out[f"ls2:{'-'.join(sorted((a, b)))}"] = f"order 2: {'-'.join(pair)}"
    return out


def plot(run: Path, layer: str = "final"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(run / "loglinear_probes.csv")))
    refs = json.load(open(run / "loglinear_refs.json"))

    def series(metric, target, lay):
        d = {}
        for r in rows:
            if r["metric"] == metric and r["target"] == target and r["layer"] == lay:
                d.setdefault(int(r["step"]), []).append(float(r["value"]))
        s = sorted(d)
        return np.array(s), np.array([np.mean(d[k]) for k in s])

    K = len(refs["shape"])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.3))
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k in range(1, K + 1):
        x, y = series("r2", f"ls{k}", layer)
        ax[0].plot(np.maximum(x, 1), y, color=cols[k - 1], label=f"order {k} (LS)")
    for t, st in [("pm1", "--"), ("me12", "-.")]:
        x, y = series("r2", t, layer)
        ax[0].plot(np.maximum(x, 1), y, "k", ls=st, lw=1, label=t)
    ax[0].set_ylim(-0.1, 1.02)
    ax[0].set_ylabel(f"held-out R² ({layer})")
    ax[0].set_title("log-linear terms in the residual stream")
    groups = sorted({r["target"] for r in rows if ":" in r["target"]})
    names = group_labels(run)
    for i, g in enumerate(groups):
        x, y = series("r2", g, layer)
        ax[1].plot(np.maximum(x, 1), y, color=cols[i % len(cols)], ls="-" if g.startswith("ls2") else ":",
                   label=names.get(g, g))
    ax[1].set_ylim(-0.1, 1.02)
    ax[1].set_ylabel(f"held-out R² ({layer})")
    ax[1].set_title("by factor (order 1) and pair type (order 2)")
    exact0 = 1e-12  # exact references below this are zero up to rounding (e.g. order <= 2 with 2 factors)
    shown = []
    x, y = series("kl", "model", "")
    ax[2].plot(np.maximum(x, 1), y, "k", lw=2, label="model")
    shown.append(y)
    sty = {"readout_ls1": (cols[0], "-"), "readout_ls12": (cols[1], "-"), "readout_pm1": (cols[0], "--"),
           "readout_me12": (cols[1], "--"), "swap_true1_probed2": (cols[2], ":"), "swap_probed1_true2": (cols[3], ":")}
    for t, (c, st) in sty.items():
        x, y = series("kl", t, layer)
        ax[2].plot(np.maximum(x, 1), y, color=c, ls=st, label=t.replace("readout_", "readout "))
        shown.append(y)
    zero = []
    for t, c, st in [("ls1", cols[0], ":"), ("ls12", cols[1], ":"), ("pm1", cols[0], "-."), ("me12", cols[1], "-.")]:
        if refs[t] < exact0:
            zero.append(t)
            continue
        ax[2].axhline(refs[t], color=c, ls=st, lw=0.8, label=f"exact {t}")
        shown.append(np.array([refs[t]]))
    ax[2].set_yscale("log")
    vals = np.concatenate(shown)
    vals = vals[np.isfinite(vals) & (vals > exact0)]
    if len(vals):  # fit the range to the curves and the drawn references
        ax[2].set_ylim(vals.min() / 2, vals.max() * 2)
    ax[2].set_ylabel("KL(bayes || ·), nats / joint token")
    ax[2].set_title("readouts (lines) vs exact (thin horizontal)"
                    + (f"\nexact {', '.join(zero)} = 0, not drawn" if zero else ""))
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False)
    fig.suptitle(f"{run_label(run)}\nlog-linear terms of the {' x '.join(map(str, refs['shape']))} belief table")
    fig.tight_layout()
    path = run / "loglinear_probes.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Locating runs and their docs folders
# ---------------------------------------------------------------------------

OUTPUTS = ["loglinear_probes.csv", "loglinear_refs.json", "loglinear_probes.png"]


def run_name(folder: Path) -> str | None:
    try:
        return (yaml.safe_load(open(folder / "config.yaml")) or {}).get("name")
    except (OSError, yaml.YAMLError):
        return None


def docs_index(docs: Path) -> dict[str, Path]:
    """Run name -> docs folder, for every exported run (a config.yaml next to a done.json)."""
    out = {}
    for c in sorted(docs.rglob("config.yaml")):
        name = run_name(c.parent)
        if name and (c.parent / "done.json").exists():
            if name in out:
                print(f"warning: {name} is exported twice ({out[name]}, {c.parent}); using the first")
                continue
            out[name] = c.parent
    return out


def runs_from_docs(index: dict[str, Path], runs_root: Path) -> list[Path]:
    """The training-run folders behind the exported runs (runs_root / name)."""
    return [runs_root / name for name in index]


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
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"),
                    help="where exported runs live (searched recursively)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="out_dir of the training runs")
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--export-only", action="store_true", help="only copy existing results to the docs folders")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--layers", default="final,final_ln,concat")
    ap.add_argument("--rows", type=int, default=50_000, help="(sequence, position) rows used for probes")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    layers = [s_.strip() for s_ in a.layers.split(",") if s_.strip()]
    index = docs_index(Path(a.docs)) if Path(a.docs).is_dir() else {}
    if a.runs:
        runs = []
        for p in map(Path, a.runs):
            runs += [p] if (p / "config.yaml").exists() else sorted(c.parent for c in p.rglob("config.yaml"))
    else:
        runs = runs_from_docs(index, Path(a.runs_root))
        print(f"{len(runs)} exported runs under {a.docs}")
    device = None
    for run in runs:
        try:
            if not (run / "config.yaml").exists():
                print(f"{run}: not found, skipped")
                continue
            if not (a.export_only or a.plot_only):
                if (run / "loglinear_probes.csv").exists() and not a.force:
                    print(f"{run}: already done (--force recomputes)")
                elif not (run / "checkpoints").is_dir():
                    print(f"{run}: no checkpoints, skipped")
                    continue
                else:
                    if torch is None:
                        raise ImportError("computing probes needs torch (plotting and export do not)")
                    if device is None:
                        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                    process_run(run, device, layers, a.rows, a.test_frac, a.ridge, a.quiet)
            if (run / "loglinear_probes.csv").exists():
                if not a.export_only:
                    print(f"{run}: wrote {plot(run, layers[0])}", flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
