"""Is g the bottleneck? Patch the exact g into the residual stream of earlier checkpoints. (GPU)

    python scripts/paper5_g_patch.py                          # every noisy run exported to docs/5-factor
    python scripts/paper5_g_patch.py runs/paper5_noise/eps0.5
    python scripts/paper5_g_patch.py RUN --vars g,g_prev      # also patch g_prev
    python scripts/paper5_g_patch.py RUN --plot-only
    python scripts/paper5_g_patch.py --add --edits random_mean   # add an edit to the existing results
    python scripts/paper5_g_patch.py --table                  # cross-run table docs/5-factor/g_patch_runs.csv

Probes read g (P(last token genuine)) linearly from the residual stream, and the model passes
`last_token` and `factored` about when they do (docs/5-factor/README.md, section 6). Timing does not
show that g limits the output. Here, at every weight checkpoint, member and residual stage l
(0 = embeddings, i = after block i), an affine probe y ~ h.w + c of the variable is fitted on
training sequences (rows with t >= 2 tokens seen), and on held-out sequences the stream at stage l
is edited so that the probe reads a chosen value y*, with the smallest change along a direction v,

    h' = h + v (y* - h.w - c) / (w.v),

and the rest of the model runs on h' (bsg.model's edit hook). Directions (--directions):
  pattern  v = S w, S the features' covariance on the training rows: the direction along which the
           variable varies in the stream ("patterns" rather than "filters", Haufe et al. 2014)
  probe    v = w: the smallest edit in the Euclidean norm
Edits (--edits):
  exact     y* = the exact filter's value: does knowing it precisely move the output towards Bayes?
  mean      y* = its mean on the training rows: does removing it hurt (is it used at all)?
  shuffled  y* = the exact values of other rows (same distribution, wrong rows): control
  random    the exact edit's size per row, along a random unit direction: control for exact
  random_mean  the mean edit's size per row, along the same random direction: control for mean
Modes (--modes):
  all   every position with t >= 2 is patched in one pass; later positions also read the patched
        earlier ones (for g: also g at t-1, which is g_prev)
  here  only the position whose output is read (one pass per position)

The output at the held-out rows is split as in scripts/paper5_fisher_split.py: the fraction of each
part of the step from `factored` to Bayes that the model has taken (first order, Bloch-Bloch,
Mess3-Bloch, Mess3-Mess3), the single-direction phi and KL(bayes || model), unpatched (edit "none")
and for every edit. Readings:
  - exact raises the pair parts before the model overtakes `factored`, less later -> g limits them
  - exact moves nothing -> what is missing is turning g into the pair correlations (each factor's d)
  - mean lowers parts already taken -> the model reads g along this direction
  - shuffled / random: the size of a meaningless edit of the same kind
A null result is weak (the model may hold g in other directions or nonlinearly); a positive one is
strong. The fractions read as such only near `factored` (fisher_split's orthogonal error).

Results: <run>/g_patch.csv (step, member, var, layer, mode, direction, edit, target, value; the
unpatched model has var/layer/mode/direction "-" and edit "none"; target "probe_r2" is the probe's
held-out R^2), <var>_patch_<mode>.png (pattern direction) and g_patch_summary.json, copied to the
run's docs folder; --table writes one line per exported run to <docs>/g_patch_runs.csv (see
run_table_row). Needs torch and the run's checkpoints; --plot-only and --export-only work from the
CSV alone.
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

from paper5_fisher_split import COLORS, LABELS  # noqa: E402
from bsg.labels import run_label  # noqa: E402
from paper5_loglinear_probes import docs_index, run_name  # noqa: E402
from paper5_noise_surprise import MIN_T  # noqa: E402

try:  # torch only for computing
    import torch

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_fisher_split import model_rows, parts, references  # noqa: E402
    from paper5_loglinear_probes import activations  # noqa: E402
    from paper5_noise_surprise import build  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "var", "layer", "mode", "direction", "edit", "target", "value"]
VARS = ["g", "g_prev"]
DIRECTIONS = ["pattern", "probe"]
EDITS = ["exact", "mean", "shuffled", "random", "random_mean"]
RANDOM_EDITS = {"random": "exact", "random_mean": "mean"}  # control -> the edit whose size it has
MODES = ["all", "here"]
MIN_PROBE_R2 = 0.1  # stages where the probe never reaches this are left out of the figures


# ---------------------------------------------------------------------------
# The edit (numpy or torch)
# ---------------------------------------------------------------------------

def edit_stream(h, w, c, v, y, mask, u=None):
    """Edit the residual stream h (E, B, L, D) so that the probe h.w + c reads y (B, L) where mask
    (B, L, 0/1) is set, moving along v: h + v (y - h.w - c) / (w.v). w, v (E, D), c (E,). With a
    unit direction u (E, D), the same edit size per row (|v| times the coefficient) goes along u
    instead. y must be finite everywhere (its value off the mask is ignored); y (E, B, L) gives each
    member its own target."""
    yhat = (h * w[:, None, None, :]).sum(-1) + c[:, None, None]
    y = y if y.ndim == h.ndim - 1 else y[None]
    k = (y - yhat) / (w * v).sum(-1)[:, None, None] * mask[None]
    if u is None:
        return h + k[..., None] * v[:, None, None, :]
    size = k * ((v * v).sum(-1) ** 0.5)[:, None, None]
    return h + size[..., None] * u[:, None, None, :]


def shuffle_masked(y: np.ndarray, mask: np.ndarray, rng) -> np.ndarray:
    """y with its values on the mask permuted among the masked cells (same distribution, wrong rows)."""
    out = y.copy()
    idx = np.nonzero(mask.ravel())[0]
    out.ravel()[idx] = y.ravel()[idx][rng.permutation(len(idx))]
    return out


# ---------------------------------------------------------------------------
# One run (torch)
# ---------------------------------------------------------------------------

def setup(cfg: dict, device, vars_: list[str], n_rows: int, test_frac: float):
    """Eval set split by sequence: probe rows from the training sequences, held-out sequences to
    patch, exact values of the variables on the held-out grid, and the fisher_split parts there."""
    ev, ex, rows, T, checks = build(cfg, device, 10 ** 12)  # all rows with t >= MIN_T, shuffled
    n, L = ev.inputs.shape
    r = rows.cpu().numpy()
    seq, pos = r // L, r % L
    n_test = max(1, min(int(n * test_frac), max(1, n_rows // max(1, L - MIN_T))))
    s0 = n - n_test
    rng = np.random.default_rng(cfg["seed"] + 7)
    tr = np.nonzero(seq < s0)[0]
    tr = tr[rng.permutation(len(tr))[:n_rows]]
    te = np.nonzero(seq >= s0)[0]
    te = te[np.lexsort((pos[te], seq[te]))]
    tr_t, te_t = (torch.as_tensor(i, device=rows.device) for i in (tr, te))
    grid = {}
    for v in vars_:
        Y = np.zeros((n_test, L))
        Y[seq[te] - s0, pos[te]] = T[v][te_t, 0].cpu().numpy()
        grid[v] = Y
    mask = np.zeros((n_test, L))
    mask[:, MIN_T:] = 1.0
    if int(mask.sum()) != len(te):
        raise RuntimeError("held-out rows do not cover every position with t >= MIN_T")
    total = n * L
    flat = rows[te_t].to(ev.inputs.device)
    G = np.maximum(ex.table(ev.beliefs.reshape(total, -1)[flat].double().cpu().numpy()), 1e-300)
    f = np.maximum(ev.refs["factored"].reshape(total, -1)[flat].double().cpu().numpy(), 1e-300)
    b = np.maximum(ev.refs["bayes"].reshape(total, -1)[flat].double().cpu().numpy(), 1e-300)
    checks["exact table -> Bayes"] = float(np.abs(ex.predict(G) - b).max())
    if checks["exact table -> Bayes"] > 1e-8:
        raise RuntimeError(f"tables do not reproduce Bayes ({checks['exact table -> Bayes']:.1e})")
    Pd = parts(G, f, b, ex.shape, ex.hmm, ex.predict)
    fit, refs = references(Pd, f, b)
    return dict(ev=ev, ex=ex, L=L, s0=s0, n_test=n_test, tr_rows=rows[tr_t], te_rows=rows[te_t],
                y_tr={v: T[v][tr_t] for v in vars_}, y_te={v: T[v][te_t] for v in vars_},
                grid=grid, mask=mask, s_te=seq[te] - s0, p_te=pos[te], fit=fit, refs=refs,
                bayes_dir=Pd["bayes"], f=f, b=b, checks=checks)


@torch.no_grad() if torch is not None else (lambda f: f)
def held_out_logp(model, S: dict, edit=None, chunk: int = 512) -> np.ndarray:
    """log p of the model at the held-out rows (E, R, V), optionally with edit(i, h, a, b) applied to
    the held-out sequences a:b (relative to S['s0'])."""
    ev, s0, E = S["ev"], S["s0"], model.E
    s_te, p_te = S["s_te"], S["p_te"]  # sorted by sequence, so each chunk's rows are contiguous
    out = []
    for a in range(0, S["n_test"], chunk):
        bb = min(S["n_test"], a + chunk)
        idx = np.nonzero((s_te >= a) & (s_te < bb))[0]
        inp = ev.inputs[s0 + a:s0 + bb].unsqueeze(0).expand(E, -1, -1)
        hook = None if edit is None else (lambda i, h, a=a, bb=bb: edit(i, h, a, bb))
        logits = model(inp, edit=hook)
        dev = logits.device
        sel = logits[:, torch.as_tensor(s_te[idx] - a, device=dev), torch.as_tensor(p_te[idx], device=dev)]
        out.append(torch.log_softmax(sel.double(), -1).cpu().numpy())
    return np.concatenate(out, 1)


def process_run(run: Path, device, vars_, directions, edits, modes, n_rows: int, test_frac: float,
                ridge: float, quiet: bool, merge: bool = False) -> Path:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    S = setup(cfg, device, vars_, n_rows, test_frac)
    ex, L, fit = S["ex"], S["L"], S["fit"]
    if S["refs"]["gap"] < 1e-12:
        raise ValueError("factored = bayes here (no noise?): nothing to split")
    if not quiet:
        print(f"{run}: {len(S['tr_rows'])} probe rows, {S['n_test']} held-out sequences ({len(S['te_rows'])} rows); "
              f"gap {S['refs']['gap']:.2e}; checks " + ", ".join(f"{k} {v:.1e}" for k, v in S["checks"].items()),
              flush=True)
    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), ex.V + int(cfg["data"]["bos"]), ex.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    E, D = model.E, int(cfg["model"]["d_model"])
    layers = [str(i) for i in range(int(cfg["model"]["n_layers"]) + 1)]
    gen = torch.Generator().manual_seed(cfg["seed"] + 11)
    U = torch.randn(E, D, generator=gen, dtype=torch.float64)
    U = (U / U.norm(dim=1, keepdim=True)).to(device)
    rng = np.random.default_rng(cfg["seed"] + 13)
    mask_all = torch.as_tensor(S["mask"], device=device)
    tag = dict(var="-", layer="-", mode="-", direction="-", edit="none")
    out = []

    def record(logp, step, **kw):
        for e in range(E):
            for row in model_rows(fit, S["bayes_dir"], S["f"], S["b"], logp[e], step, e):
                out.append({**row, **tag, **kw})

    for n_ck, ck in enumerate(cks):
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        base = held_out_logp(model, S)
        if n_ck == 0:
            same = held_out_logp(model, S, edit=lambda i, h, a, b: h)
            if np.abs(same - base).max() > 1e-6:
                raise RuntimeError("the identity edit changes the output")
        record(base, step)
        acts_tr = activations(model, S["ev"], S["tr_rows"], layers)[0]
        acts_te = activations(model, S["ev"], S["te_rows"], layers)[0]
        for var in vars_:
            y_tr, y_te = S["y_tr"][var], S["y_te"][var]
            targets = {"exact": S["grid"][var], "random": S["grid"][var],
                       "mean": np.full_like(S["grid"][var], float(y_tr.mean())),
                       "shuffled": shuffle_masked(S["grid"][var], S["mask"], rng)}
            for ctl, like in RANDOM_EDITS.items():
                targets[ctl] = targets[like]
            for l in layers:
                X = acts_tr[l]
                W, C, Sw = [], [], []
                for e in range(E):
                    w_, c_ = _fit_affine(X[e], y_tr, ridge)
                    W.append(w_[:, 0])
                    C.append(c_[0])
                    Xc = X[e] - X[e].mean(0)
                    Sw.append(Xc.T @ (Xc @ w_[:, 0]) / len(Xc))
                    out.append(dict(step=step, member=e, var=var, layer=l, mode="-", direction="-", edit="-",
                                    target="probe_r2", value=_r2(y_te, acts_te[l][e] @ w_ + c_)))
                W, C, Sw = torch.stack(W), torch.stack(C), torch.stack(Sw)
                li = int(l)
                for direction in directions:
                    V_ = Sw if direction == "pattern" else W
                    for edit in edits:
                        Yg = torch.as_tensor(targets[edit], device=device)
                        u = U if edit in RANDOM_EDITS else None
                        for mode in modes:
                            def patch(i, h, a, b, m=None):
                                if i != li:
                                    return h
                                mk = mask_all[a:b] if m is None else m[a:b]
                                return edit_stream(h.double(), W, C, V_, Yg[a:b], mk, u).to(h.dtype)
                            if mode == "all":
                                lp = held_out_logp(model, S, edit=patch)
                            else:  # one pass per position, read only there
                                lp = np.empty_like(base)
                                for p in range(MIN_T, L):
                                    m = torch.zeros_like(mask_all)
                                    m[:, p] = 1.0
                                    sel = S["p_te"] == p
                                    lp[:, sel] = held_out_logp(model, S, edit=lambda i, h, a, b, m=m: patch(i, h, a, b, m))[:, sel]
                            record(lp, step, var=var, layer=l, mode=mode, direction=direction, edit=edit)
        if not quiet:
            print(f"  step {step:>8,}  " + progress(out, step, vars_[0], directions[0], modes[0], fit.names), flush=True)
    if merge and (run / "g_patch.csv").exists():
        out = merge_rows(list(csv.DictReader(open(run / "g_patch.csv", encoding="utf-8"))), out)
    with open(run / "g_patch.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "g_patch.csv"


def merge_rows(old: list[dict], new: list[dict]) -> list[dict]:
    """Old results plus newly computed edits (--add): the new edits replace old rows of the same var,
    direction, edit and mode; the unpatched model and the probes' R^2 stay as they were (the held-out
    split and the probe fits are the same, both are seeded)."""
    key = lambda r: (r["var"], r["direction"], r["edit"], r["mode"])  # noqa: E731
    patched = [r for r in new if r["edit"] in EDITS]
    done = {key(r) for r in patched}
    return [r for r in old if key(r) not in done] + patched


def progress(out, step, var, direction, mode, names) -> str:
    rows = [r for r in out if r["step"] == step]

    def mean(**kw):
        v = [r["value"] for r in rows if all(r[k] == x for k, x in kw.items())]
        return np.mean(v) if v else np.nan
    base = {k: mean(edit="none", target=f"frac:{k}") for k in names}
    layers = sorted({r["layer"] for r in rows if r["var"] == var and r["edit"] == "exact"}, key=int)
    s = "base " + " ".join(f"{LABELS.get(k, k)} {base[k]:+.2f}" for k in names)
    s += f" | exact {var} ({direction}, {mode}) gain per layer: " + "  ".join(
        f"L{l} [" + " ".join(f"{mean(var=var, layer=l, mode=mode, direction=direction, edit='exact', target=f'frac:{k}') - base[k]:+.2f}"
                             for k in names) + "]" for l in layers)
    return s


# ---------------------------------------------------------------------------
# Plot, summary, export (no torch)
# ---------------------------------------------------------------------------

def load(run: Path):
    rows = list(csv.DictReader(open(run / "g_patch.csv", encoding="utf-8")))
    for r in rows:
        r["step"], r["value"] = int(r["step"]), float(r["value"])
    return rows


def curve(rows, **kw):
    d = {}
    for r in rows:
        if all(r[k] == v for k, v in kw.items()):
            d.setdefault(r["step"], []).append(r["value"])
    s = sorted(d)
    return np.array(s), np.array([np.mean(d[k]) for k in s])


def part_names(rows):
    order = ["first order", "ghmm-ghmm", "ghmm-hmm", "hmm-hmm"]
    have = {r["target"][5:] for r in rows if r["target"].startswith("frac:")}
    return [k for k in order if k in have] + sorted(have - set(order))


def plot(run: Path, var: str, mode: str, direction: str = "pattern") -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load(run)
    every = sorted({r["layer"] for r in rows if r["var"] == var and r["mode"] == mode}, key=int)
    edits = [e for e in EDITS if any(r["edit"] == e and r["var"] == var and r["mode"] == mode for r in rows)]
    # stages where the probe never reads the variable get an edit of any size; it says nothing (the
    # random control there is as destructive) and would squash the other curves: left out
    r2 = {l: max([r["value"] for r in rows if r["var"] == var and r["layer"] == l and r["target"] == "probe_r2"],
                 default=1.0) for l in every}
    layers = [l for l in every if r2[l] >= MIN_PROBE_R2]
    dropped = [l for l in every if l not in layers]
    if not layers or not edits:
        return None
    last = max(int(l) for l in every)
    names = part_names(rows)
    split = any(r["target"] == "resid" for r in rows)  # KL split into along the step and orthogonal
    cols = names + (["along", "orth"] if split else ["kl_model"])
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1 + len(edits), len(cols), figsize=(3.3 * len(cols), 2.5 * (1 + len(edits))),
                           sharex=True, squeeze=False)
    for j in range(len(cols)):  # the edit rows of a column share y, so controls compare with exact
        for i in range(2, 1 + len(edits)):
            ax[i][j].sharey(ax[1][j])
    xk, kl0 = curve(rows, edit="none", target="kl_model")
    if split:
        _, res0 = curve(rows, edit="none", target="resid")
    for j, k in enumerate(cols):
        t = f"frac:{k}" if k not in ("kl_model", "along", "orth") else "kl_model"
        x, base = curve(rows, edit="none", target=t)
        xs = np.maximum(x, 1)
        a = ax[0][j]
        if k == "along":  # the unpatched model's KL and its two parts
            a.plot(xs, kl0, color="k", lw=2, label="KL(bayes ‖ model)")
            a.plot(xs, kl0 - res0, color="#257de0", lw=1.6, label="along the step to Bayes")
            a.plot(xs, res0, color="#b5452f", lw=1.6, ls="--", label="orthogonal to it")
            a.set_title("KL and its parts (fisher_split)\nunpatched model", fontsize=8)
            a.legend(fontsize=6.5)
        elif k == "orth":
            a.plot(xs, res0 / kl0, color="#b5452f", lw=2)
            a.set_title("share of KL orthogonal to the step\nunpatched model", fontsize=8)
            a.set_ylim(-0.05, 1.05)
        else:
            a.plot(xs, base, color=COLORS.get(k, "k"), lw=2)
            a.set_title(("KL(bayes ‖ model)" if k == "kl_model" else f"{LABELS.get(k, k)}: fraction taken")
                        + "\nunpatched model", fontsize=8)
        if k in ("kl_model", "along"):
            a.set_yscale("log")
        elif k != "orth":
            a.axhline(0, color="grey", lw=0.6)
            a.axhline(1, color="grey", lw=0.6, ls=":")
            a.set_ylim(-0.6, 1.4)
        for i, edit in enumerate(edits, 1):
            a = ax[i][j]
            for l in layers:
                sel = dict(var=var, layer=l, mode=mode, direction=direction, edit=edit)
                xe, ye = curve(rows, **sel, target=t)
                if not len(xe):
                    continue
                b_ = np.interp(xe, x, base)
                if k in ("along", "orth"):  # added error, as a share of the unpatched KL
                    _, re = curve(rows, **sel, target="resid")
                    r_ = np.interp(xe, xk, res0)
                    dy = ((ye - re) - (b_ - r_)) / b_ if k == "along" else (re - r_) / b_
                else:
                    dy = ye / b_ if k == "kl_model" else ye - b_
                lab = "embeddings" if l == "0" else f"after block {l}" + (" (final)" if int(l) == last else "")
                a.plot(np.maximum(xe, 1), dy, color=cmap(int(l) / max(1, last)), lw=1.6, label=lab)
            a.axhline(1 if k == "kl_model" else 0, color="grey", lw=0.8)
            what = {"kl_model": "KL ratio patched / unpatched",
                    "along": "added KL along the step / unpatched KL",
                    "orth": "added orthogonal error / unpatched KL"}.get(k, f"change in {LABELS.get(k, k)}")
            a.set_title(f"{edit} {var}: {what}", fontsize=8)
    for i in range(1 + len(edits)):
        ax[i][0].set_ylabel("fraction" if i == 0 else "patched − unpatched", fontsize=8)
        for j in range(len(cols)):
            ax[i][j].set_xscale("log")
            ax[i][j].grid(alpha=0.3)
            ax[i][j].tick_params(labelsize=7)
    for j in range(len(cols)):
        ax[-1][j].set_xlabel("training step", fontsize=8)
    ax[1][0].legend(fontsize=6.5, title="stage patched", title_fontsize=6.5)
    how = "every position with t ≥ 2" if mode == "all" else "only the position read"
    left = ("; left out: " + ", ".join("embeddings" if l == "0" else f"after block {l}" for l in dropped)
            + f" (probe R² < {MIN_PROBE_R2:g} throughout)") if dropped else ""
    fig.suptitle(f"{run_label(run)}\npatch {var} into the residual stream ({direction} direction, {how})\n"
                 f"exact = the filter's value, mean = removed, shuffled / random (sized as exact) / "
                 f"random_mean (sized as mean) = controls{left}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = run / f"{var}_patch_{mode}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def summary(run: Path) -> dict:
    """Per var, mode, direction, edit, layer and part: the largest gain and loss in the fraction over
    the checkpoints (mean over members) and where; KL ratio at the same steps."""
    rows = load(run)
    names = part_names(rows)
    out = {}
    combos = sorted({(r["var"], r["mode"], r["direction"], r["edit"], r["layer"]) for r in rows
                     if r["edit"] in EDITS})
    for var, mode, direction, edit, l in combos:
        d = out.setdefault(var, {}).setdefault(mode, {}).setdefault(direction, {}).setdefault(edit, {})
        d[l] = {}
        for k in names:
            x, base = curve(rows, edit="none", target=f"frac:{k}")
            xe, ye = curve(rows, var=var, layer=l, mode=mode, direction=direction, edit=edit, target=f"frac:{k}")
            if not len(xe):
                continue
            dy = ye - np.interp(xe, x, base)
            i, j = int(np.argmax(dy)), int(np.argmin(dy))
            d[l][k] = {"largest gain": round(float(dy[i]), 3), "at step": int(xe[i]),
                       "largest loss": round(float(dy[j]), 3), "loss at step": int(xe[j]),
                       "last checkpoint": round(float(dy[-1]), 3)}
    with open(run / "g_patch_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return out


TABLE_STAGE = "1"  # the cross-run table: after block 1, where the edits act most in every run
TABLE_FIELDS = ["run", "last_step", "t_last_token", "first_use", "first_order", "removed", "removed_peak",
                "removed_pairs", "exact", "exact_peak", "exact_pairs", "kl_removed", "kl_exact",
                "orthogonal_share", "here_over_all", "random_max", "random_removed", "kl_random_removed"]


def run_table_row(run: Path, name: str, t_last_token: str = "") -> dict:
    """One run's line of the cross-run table (var g, pattern direction, mode all unless said, mean
    over members). Changes are patched - unpatched fractions; "peak" = largest over the checkpoints where the probe
    reaches MIN_PROBE_R2.
      first_use        first checkpoint where removing g (edit mean) at a stage whose probe reaches
                       MIN_PROBE_R2 lowers the first-order fraction by more than 0.05
      first_order      the unpatched first-order fraction at the last checkpoint
      removed, exact   change in the first-order fraction, TABLE_STAGE, last checkpoint
      *_pairs          the largest loss (removed) / gain (exact) of any pair part, any readable stage
                       and checkpoint
      kl_*             KL(bayes || model) patched / unpatched, TABLE_STAGE, last checkpoint
      orthogonal_share how much of the KL added by removing g is error orthogonal to every part
                       (fisher_split's resid), TABLE_STAGE, last checkpoint
      here_over_all    removing g only at the position read / at every position (first order)
      random_max       largest |change| of any part by the random control (sized as the exact edit)
      random_removed   change in the first-order fraction by the random edit sized as the removal
                       (random_mean), TABLE_STAGE, last checkpoint; kl_random_removed its KL ratio
                       (empty without random_mean results)"""
    rows = load(run)
    names = part_names(rows)
    acc = {}
    for r in rows:
        acc.setdefault((r["var"], r["layer"], r["mode"], r["direction"], r["edit"], r["target"], r["step"]),
                       []).append(r["value"])
    M = {k: float(np.mean(v)) for k, v in acc.items()}
    steps = sorted({r["step"] for r in rows})
    last = steps[-1]
    layers = sorted({r["layer"] for r in rows if r["var"] == "g" and r["layer"] not in ("-", "0")}, key=int)
    nan = float("nan")

    def base(t, s):
        return M.get(("-", "-", "-", "-", "none", t, s), nan)

    def d(l, edit, t, s, mode="all"):
        return M.get(("g", l, mode, "pattern", edit, t, s), nan) - base(t, s)

    def ratio(l, edit, s):
        return M.get(("g", l, "all", "pattern", edit, "kl_model", s), nan) / base("kl_model", s)

    ok = [(s, l) for s in steps for l in layers if M.get(("g", l, "-", "-", "-", "probe_r2", s), -1) >= MIN_PROBE_R2]
    fo, pairs = "frac:first order", [f"frac:{k}" for k in names if k != "first order"]
    L = TABLE_STAGE
    readable = [s for s, l in ok if l == L]
    first_use = next((s for s in steps if any(d(l, "mean", fo, s) < -0.05 for ss, l in ok if ss == s)), None)
    dkl = M.get(("g", L, "all", "pattern", "mean", "kl_model", last), nan) - base("kl_model", last)
    dres = M.get(("g", L, "all", "pattern", "mean", "resid", last), nan) - base("resid", last)
    rem = d(L, "mean", fo, last)
    out = dict(run=name, last_step=last, t_last_token=t_last_token, first_use=first_use if first_use is not None else "",
               first_order=base(fo, last), removed=rem, removed_peak=min((d(L, "mean", fo, s) for s in readable), default=nan),
               removed_pairs=min((d(l, "mean", t, s) for s, l in ok for t in pairs), default=nan),
               exact=d(L, "exact", fo, last), exact_peak=max((d(L, "exact", fo, s) for s in readable), default=nan),
               exact_pairs=max((d(l, "exact", t, s) for s, l in ok for t in pairs), default=nan),
               kl_removed=ratio(L, "mean", last), kl_exact=ratio(L, "exact", last),
               orthogonal_share=dres / dkl if abs(dkl) > 1e-3 * base("kl_model", last) else nan,
               here_over_all=d(L, "mean", fo, last, "here") / rem if abs(rem) > 0.02 else nan,
               random_max=max((abs(d(l, "random", f"frac:{k}", s)) for s, l in ok for k in names), default=nan),
               random_removed=d(L, "random_mean", fo, last), kl_random_removed=ratio(L, "random_mean", last))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def study_table(docs: Path, out: Path | None = None) -> Path:
    """The cross-run table: one line per run under docs with a g_patch.csv; t_last_token from
    docs/kl_crossings.csv (scripts/paper5_kl_crossings.py) if it is there."""
    docs = Path(docs)
    out = Path(out) if out else docs / "g_patch_runs.csv"
    cross = {}
    if (docs / "kl_crossings.csv").exists():
        cross = {r["run"]: r.get("t_last_token", "") for r in csv.DictReader(open(docs / "kl_crossings.csv"))}
    lines = []
    for f in sorted(docs.rglob("g_patch.csv")):
        name = f.parent.relative_to(docs).as_posix()
        lines.append(run_table_row(f.parent, name, cross.get(name, "")))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        w.writeheader()
        w.writerows(lines)
    return out


def outputs(run: Path) -> list[Path]:
    return [p for p in [run / "g_patch.csv", run / "g_patch_summary.json", *sorted(run.glob("*_patch_*.png"))]
            if p.exists()]


def export(run: Path, index: dict[str, Path]) -> Path | None:
    name = run_name(run)
    dest = index.get(name) if name else None
    if dest is None:
        print(f"{run}: no docs folder with run name {name!r}; results stay in the run folder")
        return None
    files = outputs(run)
    for p in files:
        shutil.copy2(p, dest / p.name)
    print(f"{run}: exported {len(files)} files -> {dest}", flush=True)
    return dest


def draw(run: Path) -> list[Path]:
    rows = load(run)
    combos = sorted({(r["var"], r["mode"]) for r in rows if r["edit"] in EDITS})
    direction = "pattern" if any(r["direction"] == "pattern" for r in rows) else "probe"
    paths = [plot(run, var, mode, direction) for var, mode in combos]
    summary(run)
    return [p for p in paths if p]


def _list(s: str, allowed: list[str]) -> list[str]:
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in allowed]
    if bad:
        raise SystemExit(f"unknown {bad}; choose from {allowed}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, or folders to search for runs "
                                            "(default: every run exported to --docs)")
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"), help="where exported runs live")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="out_dir of the training runs")
    ap.add_argument("--vars", default="g", help=f"variables to patch, from {VARS}")
    ap.add_argument("--directions", default="pattern,probe")
    ap.add_argument("--edits", default=",".join(EDITS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--rows", type=int, default=20_000, help="probe rows; also caps the held-out rows")
    ap.add_argument("--test-frac", type=float, default=0.2, help="largest share of sequences held out")
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw from g_patch.csv")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--add", action="store_true",
                    help="compute only the given --vars/--directions/--edits/--modes and merge them into an "
                         "existing g_patch.csv (e.g. --add --edits random_mean)")
    ap.add_argument("--table", action="store_true",
                    help="only write the cross-run table <docs>/g_patch_runs.csv from the exported CSVs")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    vars_, directions = _list(a.vars, VARS), _list(a.directions, DIRECTIONS)
    edits, modes = _list(a.edits, EDITS), _list(a.modes, MODES)
    if a.table:
        print(f"wrote {study_table(Path(a.docs))}")
        return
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
                if (run / "g_patch.csv").exists() and not (a.force or a.add):
                    print(f"{run}: already done (--force recomputes, --add adds edits)")
                elif not (run / "checkpoints").is_dir():
                    print(f"{run}: no checkpoints, skipped")
                    continue
                elif not float(yaml.safe_load(open(run / "config.yaml"))["process"].get("noise", 0) or 0):
                    print(f"{run}: no noise, nothing to patch; skipped")
                    continue
                else:
                    if torch is None:
                        raise ImportError("computing needs torch (plotting and export do not)")
                    if device is None:
                        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                    process_run(run, device, vars_, directions, edits, modes, a.rows, a.test_frac, a.ridge, a.quiet,
                                merge=a.add and not a.force)
            if (run / "g_patch.csv").exists():
                if not a.export_only:
                    print(f"{run}: wrote " + ", ".join(str(p) for p in draw(run)), flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
