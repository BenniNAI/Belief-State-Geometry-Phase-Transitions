"""Which parts of the step from `factored` to Bayes has the model's output taken? (No training.)

    python scripts/paper5_fisher_split.py                       # every run exported to docs/5-factor
    python scripts/paper5_fisher_split.py runs/paper5_unigram   # every run below a folder
    python scripts/paper5_fisher_split.py RUN --plot-only       # redraw from the CSV
    python scripts/paper5_fisher_split.py --export-only         # only copy finished results to docs
    python scripts/paper5_fisher_split.py RUN --sizes-only      # only the exact side (the .json files)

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

Split by single pair (fisher_pairs.*): the same with one direction per factor pair instead of per pair
type, named <type>:<p>-<q> (factor indices as in the process spec), each that pair's marginals added
to the first-order ones. fisher_pairs.json adds, per pair type, the sum of the pairs' own sizes and
the size of their sum (equal if the pairs are orthogonal in the Fisher metric), to compare with the
type's own size in fisher_split.json: whether a type's share of the gap can be divided by its number
of pairs. A type with a single pair has the same direction in both splits.

Results: <run>/fisher_split.csv (step, member, target, value), fisher_split.json and fisher_split.png,
and the same for fisher_pairs;
copied to the docs folder with the same run name (as for the probes; --no-export keeps them in the
run folder). Works for the Eq. 33 channel and for skewed replacement tokens (process.noise_dist).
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

try:  # torch only for computing; --plot-only and --export-only work without it
    import torch

    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_loglinear_probes import activations, docs_index, load_run, run_name  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None
    from paper5_loglinear_probes import docs_index, run_name  # noqa: E402

FIELDS = ["step", "member", "target", "value"]
SPLITS = ("fisher_split", "fisher_pairs")  # by pair type, by single pair
OUTPUTS = [f"{n}.{x}" for n in SPLITS for x in ("csv", "json", "png")]
RELIABLE = 5.0  # coefficients are drawn bold where resid < RELIABLE x gap


# ---------------------------------------------------------------------------
# Exact parts of the step to Bayes (numpy, float64)
# ---------------------------------------------------------------------------

from bsg.exact import (FisherFit, _msum, centre, inner, ipf, pair_names, pair_split, pair_types,  # noqa: E402,F401
                       pairs_by_type, parts, references, type_split)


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

def process_run(run: Path, device, n_rows: int, quiet: bool, sizes_only: bool = False) -> Path:
    cfg, ev, tm, rows, G, P = load_run(run, device, n_rows)
    total = ev.inputs.numel()
    f = ev.refs["factored"].reshape(total, -1)[rows].clamp_min(1e-300).cpu().numpy()
    b = P.clamp_min(1e-300).cpu().numpy()
    ops = [e.cpu().numpy() for e in tm._predict_ops]
    bb = tm.b.cpu().numpy() if torch.is_tensor(tm.b) else tm.b

    def predict(Q):
        clean = np.einsum(tm._predict, Q.reshape(-1, *tm.shape), *ops).reshape(len(Q), tm.V)
        return tm.a * clean + bb

    Pd = parts(G.cpu().numpy(), f, b, tm.shape, tm.hmm, predict, pairs=True)
    fits = {}
    for name, names in (("fisher_split", type_split(Pd, tm.hmm)), ("fisher_pairs", pair_split(Pd, tm.hmm))):
        fit, refs = references(Pd, f, b, names)
        if refs["gap"] < 1e-12:
            raise ValueError("factored = bayes here (no noise?): nothing to split")
        if name == "fisher_split":
            proj = ev.refs["projected"].reshape(total, -1)[rows].cpu().numpy()
            refs["check: product of marginals vs `projected`, max abs"] = float(
                np.abs(predict(ipf(G.cpu().numpy(), tm.shape, [(i,) for i in range(tm.K)])) - proj).max())
        else:
            refs["by type"] = pairs_by_type(Pd, f, fit.beta, tm.hmm)
            refs["pair types"] = {k: v for k, v in pair_names(tm.hmm).items() if k in names}
        refs["rows"] = len(f)
        with open(run / f"{name}.json", "w") as fh:
            json.dump(refs, fh, indent=1)
        fits[name] = fit
        if not quiet:
            gap = refs["gap"]
            print(f"{run} {name}: gap {gap:.2e}; parts 1/2|D|^2 / gap " + ", ".join(
                f"{k} {v / gap:.3f}" for k, v in refs["half_sq_norm"].items()) + "; Bayes fit " + ", ".join(
                f"{k} {v:.3f}" for k, v in refs["bayes_fit"]["coefficients"].items())
                + f", resid {refs['bayes_fit']['resid']:.1e}", flush=True)
            for kind, v in refs.get("by type", {}).items():
                vals = [v["sum of the pairs' sizes"] / gap, v["size of the pairs' sum"] / gap]
                print(f"  {kind}: {v['pairs']} pairs, sum of sizes {vals[0]:.3f} gap, "
                      f"size of the sum {vals[1]:.3f} gap", flush=True)
    if sizes_only:
        return run / "fisher_pairs.json"

    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tm.V + int(cfg["data"]["bos"]), tm.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    out = {name: [] for name in fits}
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        _, logp = activations(model, ev, rows, [])
        logp = logp.cpu().numpy()
        for name, fit in fits.items():
            for e in range(model.E):
                out[name] += model_rows(fit, Pd["bayes"], f, b, logp[e], step, e)
        if not quiet:
            for name, fit in fits.items():
                m = [r for r in out[name] if r["step"] == step]
                mean = lambda t: np.mean([r["value"] for r in m if r["target"] == t])
                print(f"  step {step:>8,} {name[7:]:>5}  " + "  ".join(
                    f"{k} {mean('frac:' + k):+.2f}" for k in fit.names)
                    + f"  phi {mean('phi'):+.2f}  resid {mean('resid'):.2e}  KL {mean('kl_model'):.2e}", flush=True)
    for name, rows_ in out.items():
        with open(run / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows_)
    return run / "fisher_split.csv"


# ---------------------------------------------------------------------------
# Plot and export
# ---------------------------------------------------------------------------

LABELS = {"first order": "first order", "ghmm-ghmm": "Bloch-Bloch", "ghmm-hmm": "Mess3-Bloch",
          "hmm-hmm": "Mess3-Mess3"}
COLORS = {"first order": "#257de0", "ghmm-ghmm": "#f47230", "ghmm-hmm": "#00b894", "hmm-hmm": "#ee7fac"}


def part_label(k: str) -> str:
    """'ghmm-ghmm:3-4' -> 'Bloch-Bloch 3-4'."""
    kind, _, pair = k.partition(":")
    return f"{LABELS.get(kind, kind)} {pair}".strip()


def part_colour(k: str, keys: list[str]) -> str:
    """Colour of the pair type; single pairs of one type in shades of it."""
    import matplotlib.colors as mc
    kind = k.split(":")[0]
    base = COLORS.get(kind, "grey")
    same = [x for x in keys if x.split(":")[0] == kind]
    if ":" not in k or len(same) < 2:
        return base
    t = same.index(k) / (len(same) - 1)  # dark to light
    rgb = np.array(mc.to_rgb(base))
    return mc.to_hex(rgb * (1 - 0.45 * t) + 0.45 * t if t else rgb * 0.75)


def plot(run: Path, name: str = "fisher_split") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(run / f"{name}.csv")))
    refs = json.load(open(run / f"{name}.json"))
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
        c = part_colour(k, refs["parts"])
        size = refs["half_sq_norm"][k] / gap
        ax[0].plot(x, y, color=c, lw=0.8, alpha=0.5)
        ax[0].plot(x, np.where(ok, y, np.nan), color=c, lw=2.2,
                   label=f"{part_label(k)} (½|Δ|² = {size:.2f} gap)")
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
    by = "single pair" if name == "fisher_pairs" else "pair type"
    fig.suptitle(f"{run.name}, split by {by}: Bayes's own coefficients β " + ", ".join(
        f"{part_label(k)} {v:.2f}" for k, v in refs["bayes_fit"]["coefficients"].items())
        + f" (residual {refs['bayes_fit']['resid'] / gap:.1%} of the gap)", fontsize=9)
    fig.tight_layout()
    path = run / f"{name}.png"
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
    ap.add_argument("--sizes-only", action="store_true",
                    help="only the exact side (fisher_split.json, fisher_pairs.json): no checkpoints needed")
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
            if a.sizes_only:
                if torch is None:
                    raise ImportError("computing needs torch (plotting and export do not)")
                if device is None:
                    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                process_run(run, device, a.rows, a.quiet, sizes_only=True)
                if not a.no_export:
                    export(run, index)
                continue
            if not (a.export_only or a.plot_only):
                if all((run / f"{n}.csv").exists() for n in SPLITS) and not a.force:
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
                    for n in SPLITS:
                        if (run / f"{n}.csv").exists():
                            print(f"{run}: wrote {plot(run, n)}", flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
