"""Which parts of the step from `factored` to Bayes has the model's output taken? (No training.)

    python scripts/paper5_fisher_split.py                       # every run exported to docs/5-factor
    python scripts/paper5_fisher_split.py runs/paper5_unigram   # every run below a folder
    python scripts/paper5_fisher_split.py RUN --plot-only       # redraw from the CSV
    python scripts/paper5_fisher_split.py --export-only         # only copy finished results to docs

The fraction towards Bayes (scripts/paper5_toward_bayes.py) projects the model's step
delta = log m - log f onto Delta = log b - log f, the step from the factored predictor f to Bayes b,
in the Fisher metric at f:  <u, v> = sum_x f(x) u(x) v(x), averaged over contexts. Near f, KL is half
a squared length in this metric. Here Delta is split into parts, from the exact log-linear tables of
the joint belief (see scripts/paper5_loglinear_probes.py):

  first order    log(product of the true factor marginals) - log f: the factored filter's marginals
                 corrected to the exact ones (the model has to fit these too)
  <pair type>    log(max-ent table with all first-order marginals and the pairwise marginals of this
                 pair type) - log(product of the marginals); pair types hmm-hmm, ghmm-hmm, ghmm-ghmm
                 (Mess3-Mess3, Mess3-Bloch, Bloch-Bloch)

All directions are centred under f (the normalisation mode carries no information). The model's
step is fitted to them by least squares in the same metric,

  delta ~ sum_i c_i Delta_i + r,

and the same fit of Bayes's own step gives Delta = sum_i beta_i Delta_i + (higher orders, ~0.1% of
the gap). The pair-type directions overlap a little (a pair type's marginals also carry correlation
passed through the other factors), so beta_i is not exactly 1 (e.g. 1.00 / 0.81 / 0.99 / 0.96).
frac_i = c_i / beta_i is that part's own fraction towards Bayes: 0 = not taken, 1 = taken as far as
Bayes takes it. Each part is weighted by its effect on the next-token distribution, so a part that
is large in log-table coordinates but barely changes the tokens (the Mess3 factors) counts little.
Reported per weight checkpoint and member:

  frac:<part>  c_i / beta_i
  c:<part>     the raw coefficients
  phi          single-direction projection <delta, Delta> / |Delta|^2 (Fisher version of the
               KL-based fraction towards Bayes)
  resid        1/2 |r|^2, the error orthogonal to all parts (nats/token near f)
  step         1/2 |delta|^2, the length of the model's step
  kl_model     KL(bayes || model)

The coefficients read as fractions only while the model is near f (resid at most a few times the
gap, as for the fraction towards Bayes); early in training they are dominated by the large
first-order error. The references (fisher_split.json) give the size 1/2 |Delta_i|^2 of each part,
their correlations, and the fit of Bayes itself (coefficients ~1, residual = higher orders).

Results: <run>/fisher_split.csv (step, member, target, value), fisher_split.json and fisher_split.png;
copied to the docs folder with the same run name (as for the probes; --no-export keeps them in the
run folder). Works for the Eq. 33 channel and for skewed replacement tokens (process.noise_dist).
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
sys.path.insert(0, str(ROOT / "scripts"))

try:  # torch only for computing; --plot-only and --export-only work without it
    import torch

    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_loglinear_probes import activations, docs_index, load_run, run_name  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None
    from paper5_loglinear_probes import docs_index, run_name  # noqa: E402

FIELDS = ["step", "member", "target", "value"]
OUTPUTS = ["fisher_split.csv", "fisher_split.json", "fisher_split.png"]
RELIABLE = 5.0  # coefficients are drawn bold where resid < RELIABLE x gap


# ---------------------------------------------------------------------------
# Exact parts of the step to Bayes (numpy, float64)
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


def parts(G: np.ndarray, f: np.ndarray, b: np.ndarray, shape, hmm, predict) -> dict[str, np.ndarray]:
    """Directions (n, V) in log-probability space, centred under f: 'bayes' (the whole step) and
    its parts 'first order' and one per pair type. predict: tables (n, cells) -> (n, V)."""
    K = len(shape)
    lf = np.log(f)
    singles = [(i,) for i in range(K)]
    lp1 = np.log(predict(ipf(G, shape, singles)))
    out = {"bayes": centre(np.log(b) - lf, f), "first order": centre(lp1 - lf, f)}
    for kind, pairs in pair_types(hmm).items():
        out[kind] = centre(np.log(predict(ipf(G, shape, singles + pairs))) - lp1, f)
    return out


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


def references(P: dict[str, np.ndarray], f: np.ndarray, b: np.ndarray) -> tuple[FisherFit, dict]:
    """Fit object for the parts, and the reference numbers for fisher_split.json."""
    dirs = {k: v for k, v in P.items() if k != "bayes"}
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


def model_rows(fit: FisherFit, bayes_dir: np.ndarray, f: np.ndarray, b: np.ndarray, logm: np.ndarray,
               step: int, member: int) -> list[dict]:
    """CSV rows for one model prediction log m (n, V)."""
    delta = centre(logm - np.log(f), f)
    coef, resid = fit.fit(delta)
    beta = fit.beta
    out = [dict(step=step, member=member, target=f"c:{k}", value=v) for k, v in coef.items()]
    out += [dict(step=step, member=member, target=f"frac:{k}", value=v / beta[k]) for k, v in coef.items()]
    out += [
        dict(step=step, member=member, target="phi",
             value=inner(f, delta, bayes_dir) / inner(f, bayes_dir, bayes_dir)),
        dict(step=step, member=member, target="resid", value=resid),
        dict(step=step, member=member, target="step", value=0.5 * inner(f, delta, delta)),
        dict(step=step, member=member, target="kl_model",
             value=float((b * (np.log(b) - logm)).sum(1).mean())),
    ]
    return out


# ---------------------------------------------------------------------------
# One run (torch: eval set, model)
# ---------------------------------------------------------------------------

def process_run(run: Path, device, n_rows: int, quiet: bool) -> Path:
    cfg, ev, tm, rows, G, P = load_run(run, device, n_rows)
    total = ev.inputs.numel()
    f = ev.refs["factored"].reshape(total, -1)[rows].clamp_min(1e-300).cpu().numpy()
    b = P.clamp_min(1e-300).cpu().numpy()
    ops = [e.cpu().numpy() for e in tm._predict_ops]
    bb = tm.b.cpu().numpy() if torch.is_tensor(tm.b) else tm.b

    def predict(Q):
        clean = np.einsum(tm._predict, Q.reshape(-1, *tm.shape), *ops).reshape(len(Q), tm.V)
        return tm.a * clean + bb

    Pd = parts(G.cpu().numpy(), f, b, tm.shape, tm.hmm, predict)
    fit, refs = references(Pd, f, b)
    if refs["gap"] < 1e-12:
        raise ValueError("factored = bayes here (no noise?): nothing to split")
    proj = ev.refs["projected"].reshape(total, -1)[rows].cpu().numpy()
    refs["check: product of marginals vs `projected`, max abs"] = float(
        np.abs(predict(ipf(G.cpu().numpy(), tm.shape, [(i,) for i in range(tm.K)])) - proj).max())
    refs["rows"] = len(f)
    with open(run / "fisher_split.json", "w") as fh:
        json.dump(refs, fh, indent=1)
    if not quiet:
        print(f"{run}: gap {refs['gap']:.2e}; parts 1/2|D|^2 " + ", ".join(
            f"{k} {v:.2e}" for k, v in refs["half_sq_norm"].items()) + "; Bayes fit " + ", ".join(
            f"{k} {v:.3f}" for k, v in refs["bayes_fit"]["coefficients"].items())
            + f", resid {refs['bayes_fit']['resid']:.1e}", flush=True)

    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tm.V + int(cfg["data"]["bos"]), tm.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    out = []
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        _, logp = activations(model, ev, rows, [])
        logp = logp.cpu().numpy()
        for e in range(model.E):
            out += model_rows(fit, Pd["bayes"], f, b, logp[e], step, e)
        if not quiet:
            m = [r for r in out if r["step"] == step]
            mean = lambda t: np.mean([r["value"] for r in m if r["target"] == t])
            print(f"  step {step:>8,}  " + "  ".join(f"{k} {mean('frac:' + k):+.2f}" for k in fit.names)
                  + f"  phi {mean('phi'):+.2f}  resid {mean('resid'):.2e}  KL {mean('kl_model'):.2e}", flush=True)
    with open(run / "fisher_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "fisher_split.csv"


# ---------------------------------------------------------------------------
# Plot and export
# ---------------------------------------------------------------------------

LABELS = {"first order": "first order", "ghmm-ghmm": "Bloch-Bloch", "ghmm-hmm": "Mess3-Bloch",
          "hmm-hmm": "Mess3-Mess3"}
COLORS = {"first order": "#257de0", "ghmm-ghmm": "#f47230", "ghmm-hmm": "#00b894", "hmm-hmm": "#ee7fac"}


def plot(run: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(run / "fisher_split.csv")))
    refs = json.load(open(run / "fisher_split.json"))
    gap = refs["gap"]

    def series(target):
        d = {}
        for r in rows:
            if r["target"] == target:
                d.setdefault(int(r["step"]), []).append(float(r["value"]))
        s = sorted(d)
        return np.maximum(np.array(s), 1), np.array([np.mean(d[k]) for k in s])

    x, res = series("resid")
    ok = res < RELIABLE * gap
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for k in refs["parts"]:
        _, y = series(f"frac:{k}")
        c = COLORS.get(k, "grey")
        size = refs["half_sq_norm"][k] / gap
        ax[0].plot(x, y, color=c, lw=0.8, alpha=0.5)
        ax[0].plot(x, np.where(ok, y, np.nan), color=c, lw=2.2,
                   label=f"{LABELS.get(k, k)} (½|Δ|² = {size:.2f} gap)")
    _, phi = series("phi")
    ax[0].plot(x, np.where(ok, phi, np.nan), "k--", lw=1.2, label="φ (whole step)")
    ax[0].axhline(0, color="grey", lw=0.6)
    ax[0].axhline(1, color="grey", lw=0.6, ls=":")
    ax[0].set_ylim(-0.6, 1.4)
    ax[0].set_ylabel("fraction of the part taken (0 = factored, 1 = Bayes)")
    ax[0].set_title(f"model's step on the parts of factored → Bayes (Fisher metric)\n"
                    f"bold where the orthogonal error < {RELIABLE:g} × gap")
    for t, c, lab in [("kl_model", "k", "KL(bayes ‖ model)"), ("resid", "#c0392b", "orthogonal error ½|r|²"),
                      ("step", "#7f8c8d", "½|δ|² (model's step from factored)")]:
        xx, y = series(t)
        ax[1].plot(xx, y, color=c, label=lab)
    ax[1].axhline(gap, color="#257de0", ls="--", lw=1, label=f"gap = KL(bayes ‖ factored) = {gap:.2e}")
    ax[1].axhline(RELIABLE * gap, color="grey", ls=":", lw=1, label=f"{RELIABLE:g} × gap")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("nats / token")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle(f"{run.name}: Bayes's own coefficients β " + ", ".join(
        f"{LABELS.get(k, k)} {v:.2f}" for k, v in refs["bayes_fit"]["coefficients"].items())
        + f" (residual {refs['bayes_fit']['resid'] / gap:.1%} of the gap)", fontsize=9)
    fig.tight_layout()
    path = run / "fisher_split.png"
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
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"),
                    help="where exported runs live (searched recursively)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="out_dir of the training runs")
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--export-only", action="store_true", help="only copy existing results to the docs folders")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--rows", type=int, default=20_000, help="(sequence, position) rows")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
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
                if (run / "fisher_split.csv").exists() and not a.force:
                    print(f"{run}: already done (--force recomputes)")
                elif not (run / "checkpoints").is_dir():
                    print(f"{run}: no checkpoints, skipped")
                    continue
                else:
                    if torch is None:
                        raise ImportError("computing needs torch (plotting and export do not)")
                    if device is None:
                        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                    process_run(run, device, a.rows, a.quiet)
            if (run / "fisher_split.csv").exists():
                if not a.export_only:
                    print(f"{run}: wrote {plot(run)}", flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
