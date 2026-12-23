"""Where and when does "was the token before noise?" sit in the residual stream? Per-layer probes.

    python scripts/paper5_gprev_layers.py                          # every noisy run exported to docs/5-factor
    python scripts/paper5_gprev_layers.py runs/paper5_noise/eps0.5
    python scripts/paper5_gprev_layers.py RUN --plot-only

g_prev at position t (P(token t-1 genuine | x_1..t-1)) is exactly g at position t-1. g is linearly
readable early (scripts/paper5_noise_surprise.py), g_prev at t only late. So the question is whether
the number is computed late or computed early and moved late. This script probes, at every weight
checkpoint, member and layer (0 = embeddings, 1..n = after each block, before the final norm, and all
layers concatenated), on rows with t >= 2 tokens seen:

  g@t           g from the residual stream at t                     (computed where it is needed)
  g_prev@t-1    g_prev from the stream at t-1, where it is g          (same number, own position)
  g_prev@t      g_prev from the stream at t                          (carried or recomputed)
  g_prev_perp@t g_prev minus its affine fit on g, from the stream at t (not readable through g)
  r_perp@t      r minus its affine fit on g, from the stream at t      (the revision beyond g)

plus a model-free baseline per probe: the same affine probe on one-hot codes of the last two tokens
seen at the features' position ((x_t-1, x_t) at t, (x_t-2, x_t-1) at t-1), drawn as a dotted line. Readings:
  - g_prev@t-1 high early, g_prev@t low until late  -> computed early, moved late
  - g_prev@t appears in a middle layer and fades towards the final one -> a depth/overwrite effect
  - g_prev@t close to its token baseline -> readable from the tokens alone, not a computed variable

Held-out R² (affine, ridge-stabilised). Results: <run>/gprev_layers.csv (step, member, layer, probe,
value; baselines as step -1, layer "tokens"), gprev_layers.png, gprev_layers_summary.json (first step
the mean over members passes 0.5, per probe and layer), copied to the run's docs folder. Needs torch
and the run's checkpoints (GPU machine); --plot-only and --export-only work from the CSV alone.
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

from bsg.labels import run_label  # noqa: E402
from paper5_loglinear_probes import docs_index, run_name  # noqa: E402

try:  # torch only for the probes
    import torch

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_loglinear_probes import activations  # noqa: E402
    from paper5_noise_surprise import build  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "layer", "probe", "value"]
OUTPUTS = ["gprev_layers.csv", "gprev_layers.png", "gprev_layers_summary.json"]
# probe -> (target, position offset of the features: 0 = t, -1 = t-1)
PROBES = {"g@t": ("g", 0), "g_prev@t-1": ("g_prev", -1), "g_prev@t": ("g_prev", 0),
          "g_prev_perp@t": ("g_prev_perp", 0), "r_perp@t": ("r_perp", 0)}
TITLES = {"g@t": "g (last token genuine?) from position t",
          "g_prev@t-1": "g_prev from position t-1 (where it is g)",
          "g_prev@t": "g_prev (token before genuine?) from position t",
          "g_prev_perp@t": "g_prev ⊥ g: beyond its fit on g, from position t",
          "r_perp@t": "r ⊥ g: the revision beyond its fit on g, from position t"}


def perp(y, g, tr):
    """y minus its affine least-squares fit on g, the fit taken on the training rows."""
    A = torch.stack([torch.ones_like(g), g], 1)
    coef = torch.linalg.lstsq(A[tr], y[tr].unsqueeze(1)).solution
    return y - (A @ coef).squeeze(1)


def targets(T, tr):
    g, gp, r = T["g"][:, 0], T["g_prev"][:, 0], T["r"][:, 0]
    return {"g": g, "g_prev": gp, "g_prev_perp": perp(gp, g, tr), "r_perp": perp(r, g, tr)}


def token_features(ev, rows, V: int, back: int = 0):
    """One-hot codes of the last two tokens seen at each row, `back` positions earlier: (R, 2V) float64.
    back = 0: (x_t-1, x_t); back = 1: (x_t-2, x_t-1), the BOS id at t = 2."""
    n, L = ev.inputs.shape
    seq, p = rows // L, rows % L - back
    x_t, x_prev = ev.inputs[seq, p].long(), ev.inputs[seq, p - 1].long()
    F = torch.zeros(len(rows), 2 * V, dtype=torch.float64, device=rows.device)
    F[torch.arange(len(rows)), x_prev] = 1.0
    F[torch.arange(len(rows)), V + x_t] = 1.0
    return F


def fit_r2(X, y, tr, te, ridge):
    W, b0 = _fit_affine(X[tr], y[tr].unsqueeze(1), ridge)
    return _r2(y[te].unsqueeze(1), X[te] @ W + b0)


def process_run(run: Path, device, n_rows: int, test_frac: float, ridge: float, quiet: bool) -> Path:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    ev, ex, rows, T, checks = build(cfg, device, n_rows)
    n, L = ev.inputs.shape
    assert int((rows % L).min()) >= 2, "rows need t >= 2 so that position t-1 has seen a token"
    R = len(rows)
    n_tr = int(R * (1 - test_frac))
    tr, te = slice(0, n_tr), slice(n_tr, R)
    Y = targets(T, tr)
    n_layers = int(cfg["model"]["n_layers"])
    layers = [str(i) for i in range(n_layers + 1)] + ["concat"]
    out = []
    Vb = ex.V + int(cfg["data"]["bos"])
    F = {0: token_features(ev, rows, Vb), -1: token_features(ev, rows, Vb, back=1)}
    for probe, (tgt, off) in PROBES.items():  # the last two tokens seen at the features' position
        out.append(dict(step=-1, member=-1, layer="tokens", probe=probe, value=fit_r2(F[off], Y[tgt], tr, te, 1e-3)))
    if not quiet:
        print(f"{run}: {R} rows; checks " + ", ".join(f"{k} {v:.1e}" for k, v in checks.items()), flush=True)
        print("  token baselines: " + "  ".join(f"{r['probe']} {r['value']:.3f}" for r in out), flush=True)
    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    tc = cfg["train"]
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), ex.V + int(cfg["data"]["bos"]), ex.V,
                                int(cfg["data"]["ctx_len"]), int(tc["n_seeds"]), seed=cfg["seed"]).to(device).eval()
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        both = activations(model, ev, torch.cat([rows, rows - 1]), layers)[0]  # one forward pass
        acts = {0: {l: v[:, :R] for l, v in both.items()}, -1: {l: v[:, R:] for l, v in both.items()}}
        for e in range(model.E):
            for l in layers:
                for probe, (tgt, off) in PROBES.items():
                    out.append(dict(step=step, member=e, layer=l, probe=probe,
                                    value=fit_r2(acts[off][l][e], Y[tgt], tr, te, ridge)))
        if not quiet:
            m = [r for r in out if r["step"] == step]
            mean = lambda p, l: np.mean([r["value"] for r in m if r["probe"] == p and r["layer"] == l])
            print(f"  step {step:>8,}  " + "  ".join(
                f"{p} [" + " ".join(f"{mean(p, l):.2f}" for l in layers) + "]" for p in PROBES), flush=True)
    with open(run / "gprev_layers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "gprev_layers.csv"


# ---------------------------------------------------------------------------
# Summary, plot, export (no torch)
# ---------------------------------------------------------------------------

def load(run: Path):
    return list(csv.DictReader(open(run / "gprev_layers.csv", encoding="utf-8")))


def series(rows, probe, layer):
    d = {}
    for r in rows:
        if r["probe"] == probe and r["layer"] == layer and int(r["step"]) >= 0:
            d.setdefault(int(r["step"]), []).append(float(r["value"]))
    s = sorted(d)
    return np.maximum(np.array(s), 1), np.array([np.mean(d[k]) for k in s])


def layer_names(rows):
    ls = sorted({r["layer"] for r in rows if r["layer"] not in ("concat", "tokens")}, key=int)
    return ls + (["concat"] if any(r["layer"] == "concat" for r in rows) else [])


def summary(run: Path) -> dict:
    rows = load(run)
    out = {"first step with R2 > 0.5 (mean over members)": {}, "last checkpoint": {}, "token baseline": {}}
    for p in PROBES:
        out["first step with R2 > 0.5 (mean over members)"][p] = {}
        out["last checkpoint"][p] = {}
        for l in layer_names(rows):
            x, y = series(rows, p, l)
            above = np.nonzero(y > 0.5)[0]
            out["first step with R2 > 0.5 (mean over members)"][p][l] = int(x[above[0]]) if len(above) else None
            out["last checkpoint"][p][l] = float(y[-1]) if len(y) else None
        base = [float(r["value"]) for r in rows if r["probe"] == p and r["layer"] == "tokens"]
        out["token baseline"][p] = base[0] if base else None
    with open(run / "gprev_layers_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return out


def plot(run: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load(run)
    layers = layer_names(rows)
    n_res = len([l for l in layers if l != "concat"])
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, len(PROBES), figsize=(4.2 * len(PROBES), 4.2), squeeze=False, sharey=True)
    for a, p in zip(ax[0], PROBES):
        for l in layers:
            x, y = series(rows, p, l)
            if not len(x):
                continue
            if l == "concat":
                a.plot(x, y, color="k", ls="--", lw=1.4, label="all layers")
            else:
                i = int(l)
                lab = "embeddings" if i == 0 else (f"after block {i}" + (" (final)" if i == n_res - 1 else ""))
                a.plot(x, y, color=cmap(i / max(1, n_res - 1)), lw=1.8, label=lab)
        base = [float(r["value"]) for r in rows if r["probe"] == p and r["layer"] == "tokens"]
        if base:
            a.axhline(base[0], color="grey", ls=":", lw=1.2, label="one-hot of the last two tokens there")
        a.axhline(0.5, color="grey", lw=0.5)
        a.set_xscale("log")
        a.set_ylim(-0.05, 1.02)
        a.set_xlabel("training step")
        a.set_title(TITLES[p], fontsize=9)
        a.grid(alpha=0.3)
    ax[0][0].set_ylabel("held-out R² (affine probe)")
    ax[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{run_label(run)}\nwhere is 'was the token before noise?' (g_prev at t = g at t-1)", fontsize=10)
    fig.tight_layout()
    path = run / "gprev_layers.png"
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
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"), help="where exported runs live")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="out_dir of the training runs")
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw from gprev_layers.csv")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--rows", type=int, default=20_000, help="(sequence, position) rows")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=1e-6)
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
                if (run / "gprev_layers.csv").exists() and not a.force:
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
                    process_run(run, device, a.rows, a.test_frac, a.ridge, a.quiet)
            if (run / "gprev_layers.csv").exists():
                if not a.export_only:
                    s = summary(run)
                    print(f"{run}: wrote {plot(run)}; first step R2 > 0.5: "
                          + json.dumps(s["first step with R2 > 0.5 (mean over members)"], ensure_ascii=False), flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
