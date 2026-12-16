"""Does the model get the corrected marginals from g as a shortcut? (GPU; --exact runs on the CPU)

    python scripts/paper5_g_shortcut.py --exact                 # exact split only, every run under docs/5-factor (CPU)
    python scripts/paper5_g_shortcut.py                         # model fits: every noisy run exported to docs/5-factor
    python scripts/paper5_g_shortcut.py runs/paper5_noise/eps0.5
    python scripts/paper5_g_shortcut.py RUN --plot-only
    python scripts/paper5_g_shortcut.py --table                 # cross-run table docs/5-factor/g_shortcut_runs.csv

The corrected marginals (fisher_split's first-order part) come from r, how much x_t revises whether
x_(t-1) was genuine. Exactly, the belief after x_t is the mixture of the two readings of x_(t-1),
each updated with x_t, weighted by s = g' + r (g' = g_prev):

    eta_t = s step(eta_A, x_t) + (1 - s) step(eta_N, x_t).

r is about 90% a function of g (scripts/paper5_g_exact.py), and the mediation test showed that in
3M+2B about half of the revision route rides on g. Hypothesis: the model uses g as a shortcut for r.
Test: build the same mixture with r replaced by what g predicts of it, rhat = E[r | g] (binned over
the rows), and take the first-order direction of that "proxy" belief, u_proxy, the same way as
fisher_split takes the first-order direction of Bayes; the rest, u_resid = u_first order - u_proxy,
is what only the true r gives. Fit the model's output (log m - log factored, Fisher metric at
factored, as fisher_split) on u_proxy, u_resid and the pair parts; fraction = coefficient / Bayes's.

Prediction: a model that gets the corrected marginals through g takes more of the proxy part than
of the residual part; one that computes the revision directly takes both alike. Also with
rhat = E[r | g, g_prev] (the model has g_prev too: proxy "g,g_prev").

Results: <run>/g_shortcut.csv (step, member, proxy, target, value), g_shortcut.json (the exact
split: sizes, correlations, eta^2 of r), g_shortcut.png, copied to the run's docs folder; --exact
writes <docs>/g_shortcut_exact.csv (exact split per run, from sampled sequences, no model).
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

from paper5_fisher_split import FisherFit, centre, inner, ipf, parts  # noqa: E402
from paper5_g_exact import bin_index, edges  # noqa: E402
from paper5_loglinear_probes import docs_index, run_name  # noqa: E402
from paper5_noise_surprise import MIN_T, Exact  # noqa: E402

try:  # torch only for the model fits
    import torch

    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_g_patch import held_out_logp, setup  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "proxy", "target", "value"]
OUTPUTS = ["g_shortcut.csv", "g_shortcut.json", "g_shortcut.png"]
PROXIES = {"g": 1, "g,g_prev": 2}  # proxy -> how many variables rhat is binned in
N_BINS = {1: 40, 2: 15}


# ---------------------------------------------------------------------------
# Exact split (numpy)
# ---------------------------------------------------------------------------

def conditional_mean(y: np.ndarray, cols: list[np.ndarray], n_bins: int) -> np.ndarray:
    """E[y | cols] by joint quantile bins (fitted on the same rows)."""
    idx = bin_index(cols, [edges(c, n_bins) for c in cols])
    n = int(idx.max()) + 1
    cnt = np.bincount(idx, minlength=n)
    return (np.bincount(idx, weights=y, minlength=n) / np.maximum(cnt, 1))[idx]


def split(ex: Exact, eta2, eta1, x_prev, x_t, f: np.ndarray, b: np.ndarray) -> dict:
    """The exact pieces at rows with >= 2 tokens seen. eta2, eta1: beliefs before x_prev and x_t;
    f, b: factored and Bayes predictions (n, V). Returns the fisher_split parts plus, per proxy,
    u_proxy and u_resid, and checks."""
    g, _, _ = ex.genuine(eta1, x_t)
    gp, belA, belN = ex.genuine(eta2, x_prev)
    lA, lN = ex.likelihood(belA, x_t), ex.likelihood(belN, x_t)
    s = gp * lA / (gp * lA + (1 - gp) * lN)
    r = s - gp
    stA, stN = ex.step(belA, x_t), ex.step(belN, x_t)
    eta_t = s[:, None] * stA + (1 - s[:, None]) * stN
    G = np.maximum(ex.table(eta_t), 1e-300)
    P = parts(G, f, b, ex.shape, ex.hmm, ex.predict)
    lf = np.log(f)
    singles = [(i,) for i in range(ex.K)]
    out = {"P": P, "g": g, "g_prev": gp, "r": r, "proxies": {},
           "checks": {"mixture vs Bayes": float(np.abs(ex.predict(G) - b).max())}}
    for name, nv in PROXIES.items():
        cols = [g] if nv == 1 else [g, gp]
        rhat = conditional_mean(r, cols, N_BINS[nv])
        sh = np.clip(gp + rhat, 0.0, 1.0)
        Gp = np.maximum(ex.table(sh[:, None] * stA + (1 - sh[:, None]) * stN), 1e-300)
        u_proxy = centre(np.log(ex.predict(ipf(Gp, ex.shape, singles))) - lf, f)
        out["proxies"][name] = {"proxy": u_proxy, "resid": P["first order"] - u_proxy,
                                "eta2": float(1 - ((r - rhat) ** 2).mean() / r.var())}
    return out


def proxy_fit(f: np.ndarray, sp: dict, name: str) -> FisherFit:
    """Fit object on u_proxy, u_resid and the pair parts, with Bayes's coefficients as fit.beta."""
    P = sp["P"]
    dirs = {"proxy": sp["proxies"][name]["proxy"], "resid": sp["proxies"][name]["resid"],
            **{k: v for k, v in P.items() if k not in ("bayes", "first order")}}
    fit = FisherFit(f, dirs)
    fit.beta, _ = fit.fit(P["bayes"])
    return fit


def exact_summary(f: np.ndarray, sp: dict, gap: float) -> dict:
    """Per proxy: eta^2 of r, the sizes of the two parts as Bayes takes them (fraction of the gap),
    and their correlation in the Fisher metric."""
    out = {}
    for name in PROXIES:
        fit = proxy_fit(f, sp, name)
        up, ur = sp["proxies"][name]["proxy"], sp["proxies"][name]["resid"]
        out[name] = {"eta2 of r": sp["proxies"][name]["eta2"],
                     "proxy share of gap": 0.5 * fit.beta["proxy"] ** 2 * inner(f, up, up) / gap,
                     "resid share of gap": 0.5 * fit.beta["resid"] ** 2 * inner(f, ur, ur) / gap,
                     "correlation proxy-resid": inner(f, up, ur) / np.sqrt(inner(f, up, up) * inner(f, ur, ur)),
                     "beta": fit.beta}
    return out


def exact_rows(folder: Path, n_seq: int, n_rows: int, seed: int = 0) -> dict | None:
    """Exact split from sampled sequences of the run's process (no model)."""
    cfg = yaml.safe_load(open(folder / "config.yaml"))
    spec = cfg["process"]
    if spec.get("type") != "product" or not float(spec.get("noise", 0) or 0):
        return None
    ex = Exact(spec)
    rng = np.random.default_rng(seed)
    tokens, beliefs = ex.sample(n_seq, int(cfg["data"]["ctx_len"]) - 1, rng)
    fact = ex.factored(tokens)
    n, L1 = beliefs.shape[:2]
    flat = np.array([(i, t) for i in range(n) for t in range(MIN_T, L1)])
    flat = flat[rng.permutation(len(flat))[:n_rows]]
    i, t = flat[:, 0], flat[:, 1]
    f = np.maximum(ex.predict(ex.table(fact[i, t])), 1e-300)
    b = np.maximum(ex.predict(ex.table(beliefs[i, t])), 1e-300)
    sp = split(ex, beliefs[i, t - 2], beliefs[i, t - 1], tokens[i, t - 2], tokens[i, t - 1], f, b)
    gap = float((b * (np.log(b) - np.log(f))).sum(1).mean())
    return {"checks": sp["checks"], "gap": gap, **exact_summary(f, sp, gap)}


# ---------------------------------------------------------------------------
# Model fits over checkpoints (torch)
# ---------------------------------------------------------------------------

def process_run(run: Path, device, n_rows: int, test_frac: float, quiet: bool) -> Path:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    S = setup(cfg, device, ["g"], n_rows, test_frac)
    ev, ex, L = S["ev"], S["ex"], S["L"]
    rows = S["te_rows"].cpu().numpy()
    seq, p = rows // L, rows % L
    beliefs = ev.beliefs.double().cpu().numpy()
    inputs = ev.inputs.cpu().numpy()
    f, b = S["f"], S["b"]
    sp = split(ex, beliefs[seq, p - 2], beliefs[seq, p - 1], inputs[seq, p - 1], inputs[seq, p], f, b)
    if sp["checks"]["mixture vs Bayes"] > 1e-8:
        raise RuntimeError(f"the two readings do not reproduce Bayes ({sp['checks']['mixture vs Bayes']:.1e})")
    gap = S["refs"]["gap"]
    info = {"rows": int(len(rows)), "gap": gap, "checks": sp["checks"], **exact_summary(f, sp, gap)}
    with open(run / "g_shortcut.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1, default=float)
    fits = {name: proxy_fit(f, sp, name) for name in PROXIES}
    if not quiet:
        print(f"{run}: {len(rows)} rows; " + "; ".join(
            f"{k}: eta2 {v['eta2 of r']:.2f}, resid {v['resid share of gap']:.3f} of gap, corr {v['correlation proxy-resid']:+.2f}"
            for k, v in info.items() if k in PROXIES), flush=True)
    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), ex.V + int(cfg["data"]["bos"]), ex.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    out = []
    lf = np.log(f)
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        logp = held_out_logp(model, S)
        for e in range(model.E):
            delta = centre(logp[e] - lf, f)
            coef, _ = S["fit"].fit(delta)
            out.append(dict(step=step, member=e, proxy="-", target="frac:first order",
                            value=coef["first order"] / S["fit"].beta["first order"]))
            for name, fit in fits.items():
                c, res = fit.fit(delta)
                for k, v in c.items():
                    out.append(dict(step=step, member=e, proxy=name, target=f"frac:{k}", value=v / fit.beta[k]))
                out.append(dict(step=step, member=e, proxy=name, target="resid", value=res))
        if not quiet:
            m = [r for r in out if r["step"] == step]
            mean = lambda pr, t: np.mean([r["value"] for r in m if r["proxy"] == pr and r["target"] == t])  # noqa: E731
            print(f"  step {step:>8,}  first order {mean('-', 'frac:first order'):+.2f}  "
                  + "  ".join(f"[{n}] proxy {mean(n, 'frac:proxy'):+.2f} resid {mean(n, 'frac:resid'):+.2f}"
                              for n in PROXIES), flush=True)
    with open(run / "g_shortcut.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "g_shortcut.csv"


# ---------------------------------------------------------------------------
# Plot, table, export
# ---------------------------------------------------------------------------

def load(run: Path) -> list[dict]:
    rows = list(csv.DictReader(open(run / "g_shortcut.csv", encoding="utf-8")))
    for r in rows:
        r["step"], r["value"] = int(r["step"]), float(r["value"])
    return rows


def curve(rows, proxy, target):
    d = {}
    for r in rows:
        if r["proxy"] == proxy and r["target"] == target:
            d.setdefault(r["step"], []).append(r["value"])
    s = sorted(d)
    return np.maximum(np.array(s), 1), np.array([np.mean(d[k]) for k in s])


def plot(run: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load(run)
    info = json.load(open(run / "g_shortcut.json")) if (run / "g_shortcut.json").exists() else {}
    fig, ax = plt.subplots(1, len(PROXIES), figsize=(7 * len(PROXIES), 4.8), squeeze=False)
    for a, name in zip(ax[0], PROXIES):
        x, y = curve(rows, "-", "frac:first order")
        a.plot(x, y, color="#257de0", lw=2.2, label="first order (fisher_split)")
        x, y = curve(rows, name, "frac:proxy")
        a.plot(x, y, color="#f47230", lw=1.8, label=f"proxy part: what E[r | {name}] gives")
        x, y = curve(rows, name, "frac:resid")
        a.plot(x, y, color="#6c5ce7", lw=1.8, label="residual part: what only the true r gives")
        a.axhline(0, color="grey", lw=0.6)
        a.axhline(1, color="grey", lw=0.6, ls=":")
        a.set_ylim(-1.0, 1.5)
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.set_ylabel("fraction of the part taken (Bayes = 1)")
        e = info.get(name, {})
        a.set_title(f"r from {name}: eta² {e.get('eta2 of r', float('nan')):.2f}; parts' share of gap "
                    f"proxy {e.get('proxy share of gap', float('nan')):.3f}, resid {e.get('resid share of gap', float('nan')):.3f};"
                    f" corr {e.get('correlation proxy-resid', float('nan')):+.2f}", fontsize=8)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle(f"{run.name}: are the corrected marginals taken from g? (proxy part > residual part = yes)", fontsize=10)
    fig.tight_layout()
    path = run / "g_shortcut.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


TABLE_FIELDS = ["run", "last_step", "first_order", "eta2_g", "resid_share_g", "corr_g", "proxy_g", "resid_g",
                "eta2_gg", "resid_share_gg", "corr_gg", "proxy_gg", "resid_gg"]


def table_row(run: Path, name: str) -> dict:
    rows = load(run)
    info = json.load(open(run / "g_shortcut.json")) if (run / "g_shortcut.json").exists() else {}
    last = max(r["step"] for r in rows)
    m = lambda pr, t: float(np.mean([r["value"] for r in rows if r["step"] == last and r["proxy"] == pr  # noqa: E731
                                     and r["target"] == t]))
    out = dict(run=name, last_step=last, first_order=m("-", "frac:first order"))
    for pr, tag in [("g", "g"), ("g,g_prev", "gg")]:
        e = info.get(pr, {})
        out.update({f"eta2_{tag}": e.get("eta2 of r", np.nan), f"resid_share_{tag}": e.get("resid share of gap", np.nan),
                    f"corr_{tag}": e.get("correlation proxy-resid", np.nan),
                    f"proxy_{tag}": m(pr, "frac:proxy"), f"resid_{tag}": m(pr, "frac:resid")})
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def study_table(docs: Path) -> Path:
    lines = [table_row(f.parent, f.parent.relative_to(docs).as_posix()) for f in sorted(docs.rglob("g_shortcut.csv"))]
    out = docs / "g_shortcut_runs.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        w.writeheader()
        w.writerows(lines)
    return out


def export(run: Path, index: dict[str, Path]) -> Path | None:
    name = run_name(run)
    dest = index.get(name) if name else None
    if dest is None:
        print(f"{run}: no docs folder with run name {name!r}; results stay in the run folder")
        return None
    files = [run / f for f in OUTPUTS if (run / f).exists()]
    for p_ in files:
        shutil.copy2(p_, dest / p_.name)
    print(f"{run}: exported {len(files)} files -> {dest}", flush=True)
    return dest


EXACT_FIELDS = ["run", "eps", "factors", "gap", "check"] + [f"{k}_{t}" for t in ("g", "gg") for k in
                                                          ("eta2", "proxy_share", "resid_share", "corr")]


def exact_table(docs: Path, n_seq: int, n_rows: int) -> Path:
    lines = []
    for c in sorted(docs.rglob("config.yaml")):
        try:
            res = exact_rows(c.parent, n_seq, n_rows)
        except Exception as e:  # keep going
            print(f"{c.parent}: FAILED ({type(e).__name__}: {e})")
            continue
        if res is None:
            continue
        spec = yaml.safe_load(open(c))["process"]
        row = dict(run=c.parent.relative_to(docs).as_posix(), eps=spec["noise"],
                   factors="+".join(f["type"] for f in spec["factors"]), gap=res["gap"],
                   check=res["checks"]["mixture vs Bayes"])
        for pr, tag in [("g", "g"), ("g,g_prev", "gg")]:
            e = res[pr]
            row.update({f"eta2_{tag}": e["eta2 of r"], f"proxy_share_{tag}": e["proxy share of gap"],
                        f"resid_share_{tag}": e["resid share of gap"], f"corr_{tag}": e["correlation proxy-resid"]})
        lines.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        print("  ".join(f"{k} {v}" for k, v in lines[-1].items()), flush=True)
    out = docs / "g_shortcut_exact.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EXACT_FIELDS)
        w.writeheader()
        w.writerows(lines)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, or folders to search for runs "
                                            "(default: every run exported to --docs)")
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"))
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--rows", type=int, default=20_000, help="caps the held-out rows")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--exact", action="store_true", help="only the exact split, from sampled sequences (CPU)")
    ap.add_argument("--seqs", type=int, default=3000, help="sequences for --exact")
    ap.add_argument("--table", action="store_true", help="only write <docs>/g_shortcut_runs.csv")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    docs = Path(a.docs)
    if a.exact:
        print(f"wrote {exact_table(docs, a.seqs, a.rows)}")
        return
    if a.table:
        print(f"wrote {study_table(docs)}")
        return
    index = docs_index(docs) if docs.is_dir() else {}
    if a.runs:
        runs = []
        for p_ in map(Path, a.runs):
            runs += [p_] if (p_ / "config.yaml").exists() else sorted(c.parent for c in p_.rglob("config.yaml"))
    else:
        runs = [Path(a.runs_root) / name for name in index]
        print(f"{len(runs)} exported runs under {docs}")
    device = None
    for run in runs:
        try:
            if not (run / "config.yaml").exists():
                print(f"{run}: not found, skipped")
                continue
            spec = yaml.safe_load(open(run / "config.yaml"))["process"]
            if not (a.export_only or a.plot_only):
                if (run / "g_shortcut.csv").exists() and not a.force:
                    print(f"{run}: already done (--force recomputes)")
                elif not (run / "checkpoints").is_dir():
                    print(f"{run}: no checkpoints, skipped")
                    continue
                elif not float(spec.get("noise", 0) or 0) or spec.get("type") != "product":
                    print(f"{run}: not a noisy product; skipped")
                    continue
                else:
                    if torch is None:
                        raise ImportError("the model fits need torch (--exact, plotting and export do not)")
                    if device is None:
                        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                    process_run(run, device, a.rows, a.test_frac, a.quiet)
            if (run / "g_shortcut.csv").exists():
                if not a.export_only:
                    print(f"{run}: wrote {plot(run)}", flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
