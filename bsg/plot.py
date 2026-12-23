"""Plots for a finished (or running) run.

    python -m bsg.plot curves RUN_DIR [--target factors]
        -> RUN_DIR/curves.png: excess loss with predicted plateau heights, KL to each
           reference predictor, probe R^2 per layer, effective dimension per layer
    python -m bsg.plot geometry RUN_DIR [--target belief] [--layer concat|final|<k>] [--member 0] [--n 8]
        -> RUN_DIR/geometry_<target>_<layer>.png: probed belief geometry across training
    python -m bsg.plot layers RUN_DIR [--target belief] [--step N] [--member 0]
        -> RUN_DIR/layers_<target>_step<N>.png: one checkpoint probed from every layer
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from .labels import config_label  # noqa: E402

REF_COLORS = {"bayes": "#222222", "unigram": "#9a9a9a", "uniform": "#e07b91", "last_token": "#c49a3a", "factored": "#2f6db5",
              "projected": "#2a9d8f",
              "frozen_source": "#b5452f", "factored_frozen": "#7b4fa8"}


def load_metrics(run: Path):
    out = []
    with open(Path(run) / "metrics.csv") as f:
        for r in csv.DictReader(f):
            r["step"] = int(r["step"])
            r["member"] = int(r["member"])
            r["value"] = float(r["value"])
            out.append(r)
    return out


def series(rows, metric, layer="", target=""):
    """{member: (steps, values)} for one metric."""
    d = defaultdict(list)
    for r in rows:
        if r["metric"] == metric and r["layer"] == layer and r["target"] == target:
            d[r["member"]].append((r["step"], r["value"]))
    return {m: tuple(np.array(v) for v in zip(*sorted(pts))) for m, pts in d.items()}


def mean_series(s):
    members = list(s)
    steps = s[members[0]][0]
    vals = np.stack([s[m][1] for m in members])
    return steps, vals


def _xs(steps):
    return np.maximum(steps, 0.5)  # show step 0 on a log axis


def default_target(structure: dict) -> str:
    if structure.get("type") == "product":
        return "factors"
    if structure.get("type") == "nonergodic":
        return "belief"
    return "belief"


def load_run(run: Path) -> dict:
    """What the curve panels need: run folder, metrics rows, references, process structure, config."""
    run = Path(run)
    return {"run": run, "rows": load_metrics(run), "ref": json.load(open(run / "reference.json")),
            "struct": json.load(open(run / "process.json"))["structure"],
            "cfg": yaml.safe_load(open(run / "config.yaml"))}


def _layer_order(x: str):
    """Stages in order: 0 (embeddings), 1..n, final_ln, concat."""
    return (x == "concat", x == "final_ln", int(x) if x.isdigit() else 0)


def _r2_layers(d: dict, target: str) -> list[str]:
    return sorted({r["layer"] for r in d["rows"] if r["metric"] == "r2" and r["target"] == target}, key=_layer_order)


# One function per panel of curves.png, all called as draw(ax, d, target, keys) with d from load_run.
# keys_<panel>(d, target) lists the panel's curves (layers, targets, pairs); it is empty if the run has
# no data for the panel. `keys` fixes the colours, so a grid over runs (bsg.grid) can pass the union and
# give a curve the same colour in every run. Axis labels and titles are set here, legends by the caller.

def keys_loss(d, target=None):
    return ["bayes"] if any(r["metric"] == "kl" and r["target"] == "bayes" for r in d["rows"]) else []


def draw_loss(a, d, target=None, keys=None):
    """Excess loss and predicted plateau heights."""
    s = series(d["rows"], "kl", "", "bayes")
    for i, (st, v) in enumerate(s.values()):
        a.plot(_xs(st), v, color="#222222", alpha=0.25, lw=0.8, label="model (each seed)" if i == 0 else None)
    st, vals = mean_series(s)
    a.plot(_xs(st), vals.mean(0), color="#222222", lw=2, label="model (mean)")
    for k, info in d["ref"].items():
        if k.startswith("_") or k == "bayes":
            continue
        a.axhline(info["mean"], ls="--", lw=1, color=REF_COLORS.get(k, "#888"), label=f"{k} predictor")
    a.set(xscale="log", yscale="log", xlabel="step", ylabel="excess loss  KL(bayes || model)  [nats/token]",
          title="Excess loss and predicted plateau heights")


def keys_refs(d, target=None):
    return sorted({r["target"] for r in d["rows"] if r["metric"] == "kl"})


def draw_refs(a, d, target=None, keys=None):
    """KL to each reference predictor."""
    curves = {k: mean_series(series(d["rows"], "kl", "", k)) for k in keys_refs(d)}
    n_max = max((len(st) for st, _ in curves.values()), default=0)
    for k, (st, vals) in curves.items():
        # references added after training (scripts/add_projected_ref.py) exist only at weight checkpoints
        # (few points, noisy): small dots on top, no line, so they don't hide the full curves
        if len(st) < n_max / 2:
            a.plot(_xs(st), vals.mean(0), ls="none", marker="o", ms=2.5, mew=0, color=REF_COLORS.get(k, None),
                   label=f"{k} (weight checkpoints)", zorder=3)
        else:
            a.plot(_xs(st), vals.mean(0), color=REF_COLORS.get(k, None), lw=1.8, label=k)
    a.set(xscale="log", yscale="log", xlabel="step", ylabel="KL(ref || model)",
          title="Distance to reference predictors (low = model behaves like it)")


def keys_probes(d, target=None):
    return _r2_layers(d, target or default_target(d["struct"]))


def draw_probes(a, d, target=None, keys=None):
    """Probe R^2 per layer for one target."""
    target = target or default_target(d["struct"])
    keys = keys or keys_probes(d, target)
    cmap = plt.get_cmap("viridis")
    for layer in keys_probes(d, target):
        st, vals = mean_series(series(d["rows"], "r2", layer, target))
        c = "#d1495b" if layer == "concat" else cmap(keys.index(layer) / max(1, len(keys) - 1))
        a.plot(_xs(st), vals.mean(0), color=c, lw=1.6, label=f"layer {layer}")
    a.set(xscale="log", ylim=(-0.05, 1.02), xlabel="step", ylabel="held-out R^2",
          title=f"Linear probe for '{target}'")


def keys_dimension(d, target=None):
    return [l for l in _r2_layers(d, target or default_target(d["struct"])) if l != "concat"]


def draw_dimension(a, d, target=None, keys=None):
    """Effective dimension (n95) per layer."""
    keys = keys or keys_dimension(d, target)
    cmap = plt.get_cmap("viridis")
    for layer in keys_dimension(d, target):
        st, vals = mean_series(series(d["rows"], "n95", layer, ""))
        a.plot(_xs(st), vals.mean(0), color=cmap(keys.index(layer) / max(1, len(keys) - 1)), lw=1.6,
               label=f"layer {layer}")
    a.set(xscale="log", xlabel="step", ylabel="# PCs for 95% variance",
          title="Effective dimension of the residual stream")


def keys_targets(d, target=None):
    return [t for t in ("belief", "factors", "weights", "source_beliefs", "source_factors")
            if any(r["metric"] == "r2" and r["target"] == t for r in d["rows"])]


def draw_targets(a, d, target=None, keys=None):
    """Probe R^2 of the main targets, all layers concatenated."""
    keys = keys or keys_targets(d)
    tcol = plt.get_cmap("tab10")
    for t in keys_targets(d):
        st, vals = mean_series(series(d["rows"], "r2", "concat", t))
        a.plot(_xs(st), vals.mean(0), color=tcol(keys.index(t)), lw=1.8, label=t)
    a.set(xscale="log", ylim=(-0.05, 1.02), xlabel="step", ylabel="held-out R^2",
          title="Probe R^2 by target (all layers concatenated)")


def _final_layer(d, target=None) -> str:
    return max(keys_dimension(d, target), key=int, default="")


def keys_overlap(d, target=None):
    final = _final_layer(d, target)
    return sorted({r["target"] for r in d["rows"] if r["metric"] == "overlap" and r["layer"] == final})


def draw_overlap(a, d, target=None, keys=None):
    """Subspace overlap between factors / sources at the final layer."""
    pairs = keys_overlap(d, target)
    if not pairs:
        a.axis("off")
        a.text(0.5, 0.5, "no factor or source structure", ha="center", va="center", color="#888")
        return
    keys = keys or pairs
    final = _final_layer(d, target)
    tcol = plt.get_cmap("tab10")
    for pr in pairs:
        st, vals = mean_series(series(d["rows"], "overlap", final, pr))
        a.plot(_xs(st), vals.mean(0), color=tcol(keys.index(pr)), lw=1.6, label=pr)
    a.set(xscale="log", ylim=(-0.02, 1.02), xlabel="step", ylabel="overlap (0 = orthogonal)",
          title=f"Subspace overlap, layer {final}")


# ---------------------------------------------------------------- eval.extras (bsg.extras)

def _targets_of(d, metric, layer=""):
    return {r["target"] for r in d["rows"] if r["metric"] == metric and r["layer"] == layer}


def _layer_colour(keys, layer):
    if layer == "concat":
        return "#d1495b"
    if layer == "final_ln":
        return "#222222"
    stages = [k for k in keys if k.isdigit()]
    return plt.get_cmap("viridis")(stages.index(layer) / max(1, len(stages) - 1))


PART_COLORS = {"first order": "#257de0", "ghmm-ghmm": "#f47230", "ghmm-hmm": "#2ca02c", "hmm-hmm": "#9467bd",
               "phi": "#222222"}


def keys_parts(d, target=None):
    t = _targets_of(d, "fisher_split")
    return [k for k in ("first order", "ghmm-ghmm", "ghmm-hmm", "hmm-hmm") if f"frac:{k}" in t] + \
        (["phi"] if "phi" in t else [])


def draw_parts(a, d, target=None, keys=None):
    """Fraction of each part of the step from `factored` to Bayes the output has taken (fisher_split)."""
    for k in keys_parts(d):
        st, vals = mean_series(series(d["rows"], "fisher_split", "", "phi" if k == "phi" else f"frac:{k}"))
        a.plot(_xs(st), vals.mean(0), color=PART_COLORS.get(k), lw=2.2 if k == "phi" else 1.6,
               ls=":" if k == "phi" else "-", label="whole step (phi)" if k == "phi" else k)
    a.axhline(0, color="#999", lw=0.6)
    a.axhline(1, color="#999", lw=0.6, ls=":")
    a.set(xscale="log", ylim=(-1.0, 1.5), xlabel="step", ylabel="fraction taken (factored 0, Bayes 1)",
          title="Parts of the step to Bayes taken by the output")


def keys_adjusted(d, target=None):
    t = _targets_of(d, "fisher_split")
    keys = [f"adj:{k}" for k in ("first order", "ghmm-ghmm", "ghmm-hmm", "hmm-hmm", "all pairs")]
    return [k for k in keys if k in t] + (["s"] if "s" in t else [])


def draw_adjusted(a, d, target=None, keys=None):
    """The fractions corrected for how much of the factored signal the model has (s)."""
    for k in keys_adjusted(d):
        st, vals = mean_series(series(d["rows"], "fisher_split", "", k))
        part = k.split(":")[-1]
        style = {"s": dict(color="#999999", lw=1.6, ls="--", label="factored signal learned (s)"),
                 "all pairs": dict(color="#222222", lw=2.2, ls=":", label="all pairs (0 = exact marginals only)")}
        a.plot(_xs(st), vals.mean(0), **style.get(part, dict(color=PART_COLORS.get(part), lw=1.6, label=part)))
    a.axhline(0, color="#999", lw=0.6)
    a.axhline(1, color="#999", lw=0.6, ls=":")
    a.set(xscale="log", ylim=(-1.0, 1.5), xlabel="step", ylabel="fraction taken / s (factored 0, Bayes 1)",
          title="Parts taken, adjusted for the factored signal")


PAIR_TYPE_NAMES = {"ghmm-ghmm": "Bloch-Bloch", "ghmm-hmm": "Mess3-Bloch", "hmm-hmm": "Mess3-Mess3"}


def keys_pairs(d, target=None):
    t = _targets_of(d, "fisher_pairs")
    pairs = [k[5:] for k in t if k.startswith("frac:") and ":" in k[5:]]
    order = list(PAIR_TYPE_NAMES)
    pairs.sort(key=lambda k: (order.index(k.split(":")[0]) if k.split(":")[0] in order else 9,
                              [int(x) for x in k.split(":")[1].split("-")]))
    return (["first order"] if pairs and "frac:first order" in t else []) + pairs


def draw_pairs(a, d, target=None, keys=None):
    """Fraction of each single pair's part of the step to Bayes the output has taken (fisher_pairs);
    pairs in shades of their type's colour."""
    keys = keys_pairs(d)
    for k in keys:
        kind = k.split(":")[0]
        same = [x for x in keys if x.split(":")[0] == kind]
        base = np.array(matplotlib.colors.to_rgb(PART_COLORS.get(kind, "#7f7f7f")))
        t = same.index(k) / max(1, len(same) - 1)
        c = base * 0.75 if len(same) > 1 and t == 0 else (base * (1 - 0.45 * t) + 0.45 * t if len(same) > 1 else base)
        st, vals = mean_series(series(d["rows"], "fisher_pairs", "", f"frac:{k}"))
        label = k if ":" not in k else f"{PAIR_TYPE_NAMES.get(kind, kind)} {k.split(':')[1]}"
        a.plot(_xs(st), vals.mean(0), color=c, lw=1.6, label=label)
    a.axhline(0, color="#999", lw=0.6)
    a.axhline(1, color="#999", lw=0.6, ls=":")
    a.set(xscale="log", ylim=(-1.0, 1.5), xlabel="step", ylabel="fraction taken (factored 0, Bayes 1)",
          title="Single pairs of the step to Bayes taken by the output")


SHORTCUT = {"g/frac:proxy": ("#f47230", "-", "E[r|g] part"), "g/frac:resid": ("#6c5ce7", "-", "beyond E[r|g]"),
            "g,g_prev/frac:proxy": ("#f47230", "--", "E[r|g,g'] part"),
            "g,g_prev/frac:resid": ("#6c5ce7", "--", "beyond E[r|g,g']")}


def keys_shortcut(d, target=None):
    t = _targets_of(d, "g_shortcut")
    return [k for k in SHORTCUT if k in t]


def draw_shortcut(a, d, target=None, keys=None):
    """First-order part split into what E[r | g] gives and the rest (g_shortcut)."""
    for k in keys_shortcut(d):
        st, vals = mean_series(series(d["rows"], "g_shortcut", "", k))
        c, ls, label = SHORTCUT[k]
        a.plot(_xs(st), vals.mean(0), color=c, ls=ls, lw=1.6, label=label)
    if keys_shortcut(d):
        st, vals = mean_series(series(d["rows"], "fisher_split", "", "frac:first order")) \
            if "frac:first order" in _targets_of(d, "fisher_split") else (None, None)
        if st is not None:
            a.plot(_xs(st), vals.mean(0), color=PART_COLORS["first order"], lw=2.2, alpha=0.6, label="first order")
    a.axhline(0, color="#999", lw=0.6)
    a.axhline(1, color="#999", lw=0.6, ls=":")
    a.set(xscale="log", ylim=(-1.0, 1.5), xlabel="step", ylabel="fraction taken (Bayes 1)",
          title="Corrected marginals: from g, or beyond it?")


NOISE = ["g", "g_prev", "r", "shift", "corr1", "marg1", "ls1", "ls2"]
NOISE_COLORS = {"g": "#f47230", "g_prev": "#c0392b", "r": "#6c5ce7", "shift": "#a29bfe", "corr1": "#257de0",
                "marg1": "#2ca02c", "ls1": "#17becf", "ls2": "#8c564b"}


def keys_noise_probes(d, target=None):
    t = _targets_of(d, "r2", "concat")
    return [k for k in NOISE if k in t] if "g" in t or "ls1" in t else []


def draw_noise_probes(a, d, target=None, keys=None):
    """Probe R^2 of the noise and log-linear targets, all stages concatenated (eval.extras)."""
    for k in keys_noise_probes(d):
        st, vals = mean_series(series(d["rows"], "r2", "concat", k))
        a.plot(_xs(st), vals.mean(0), color=NOISE_COLORS[k], lw=1.6, label=k)
    a.set(xscale="log", ylim=(-0.05, 1.02), xlabel="step", ylabel="held-out R^2 (rows with t >= 2)",
          title="Noise and log-linear targets (all stages concatenated)")


def keys_order1_layers(d, target=None):
    return _r2_layers(d, "ls1")


def draw_order1_layers(a, d, target=None, keys=None):
    """Probe R^2 of the order-1 log-linear coordinates (ls1) at each stage (eval.extras)."""
    keys = keys or keys_order1_layers(d)
    for layer in keys_order1_layers(d):
        st, vals = mean_series(series(d["rows"], "r2", layer, "ls1"))
        name = {"0": "embeddings", "final_ln": "after final norm", "concat": "concat"}.get(layer, f"block {layer}")
        a.plot(_xs(st), vals.mean(0), color=_layer_colour(keys, layer), lw=1.6, label=name)
    a.set(xscale="log", ylim=(-0.05, 1.02), xlabel="step", ylabel="held-out R^2 (rows with t >= 2)",
          title="First-order coordinates (ls1) by stage")


def keys_loglinear(d, target=None):
    t = _targets_of(d, "r2", "concat")
    return sorted(k for k in t if k.startswith("ls2:") or k.startswith("ls1:"))


def draw_loglinear(a, d, target=None, keys=None):
    """Probe R^2 of ls1 per factor and ls2 per pair type, all stages concatenated (eval.extras)."""
    keys = keys or keys_loglinear(d)
    tcol = plt.get_cmap("tab10")
    for k in keys_loglinear(d):
        st, vals = mean_series(series(d["rows"], "r2", "concat", k))
        a.plot(_xs(st), vals.mean(0), color=tcol(keys.index(k) % 10), lw=1.6,
               ls="--" if k.startswith("ls1:") else "-", label=k)
    a.set(xscale="log", ylim=(-0.05, 1.02), xlabel="step", ylabel="held-out R^2 (rows with t >= 2)",
          title="Log-linear terms per factor / pair type (concat)")


PANELS = {"loss": (draw_loss, keys_loss), "refs": (draw_refs, keys_refs), "targets": (draw_targets, keys_targets),
          "probes": (draw_probes, keys_probes), "dimension": (draw_dimension, keys_dimension),
          "overlap": (draw_overlap, keys_overlap),
          # eval.extras: drawn in curves.png only when the run has them
          "parts": (draw_parts, keys_parts), "adjusted": (draw_adjusted, keys_adjusted),
          "pairs": (draw_pairs, keys_pairs), "shortcut": (draw_shortcut, keys_shortcut),
          "noise_probes": (draw_noise_probes, keys_noise_probes), "order1_layers": (draw_order1_layers, keys_order1_layers),
          "loglinear": (draw_loglinear, keys_loglinear)}
BASE_PANELS = ["loss", "refs", "targets", "probes", "dimension", "overlap"]


def plot_curves(run: Path, target: str | None = None):
    d = load_run(run)
    target = target or default_target(d["struct"])
    names = [k for k, (_, keys) in PANELS.items() if k in BASE_PANELS or keys(d, target)]
    nrows = int(np.ceil(len(names) / 3))
    fig, ax = plt.subplots(nrows, 3, figsize=(17, 4.25 * nrows), squeeze=False)
    for a, name in zip(ax.flat, names):
        draw, keys = PANELS[name]
        draw(a, d, target)
        if keys(d, target):
            a.legend(fontsize=7 if name in ("overlap", "loglinear", "pairs") else 8,
                     ncol=2 if name == "pairs" and len(keys(d, target)) > 6 else 1)
    for a in ax.flat[len(names):]:
        a.axis("off")
    fig.suptitle(config_label(d["cfg"]), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    path = d["run"] / "curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _project(true, pred, ctx_pos):
    """2D coordinates and colours for plotting a belief target. Returns (true_2d, pred_2d,
    colours, is_rgb). Simplex targets (k = 3) are drawn in barycentric coordinates; larger
    targets are projected onto the top two principal components of the true beliefs."""
    k = true.shape[1]
    if k == 3:
        corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
        return true @ corners, pred @ corners, np.clip(true, 0, 1), True
    if k <= 2:
        t = np.stack([true[:, 0], ctx_pos], 1)
        p = np.stack([pred[:, 0], ctx_pos], 1)
        return t, p, ctx_pos, False
    mu = true.mean(0)
    _, _, Vh = np.linalg.svd(true - mu, full_matrices=False)
    P = Vh[:2].T
    # colour by true belief: top-3 principal components -> RGB, so each belief state keeps one colour
    C = (true - mu) @ Vh[:3].T
    lo, hi = C.min(0), C.max(0)
    rgb = (C - lo) / np.where(hi - lo > 1e-12, hi - lo, 1.0)
    if rgb.shape[1] < 3:
        rgb = np.concatenate([rgb, np.full((len(rgb), 3 - rgb.shape[1]), 0.5)], 1)
    return (true - mu) @ P, (pred - mu) @ P, 0.15 + 0.7 * rgb, True


def axis_key(k: int | None) -> tuple[str, str, str]:
    """(x axis, y axis, colour) of the points `_project` draws for a target of length k (None: > 3)."""
    if k == 3:
        return ("P(state 1) + P(state 2)/2", "P(state 2)·√3/2", "true belief, P(state 0, 1, 2) as red, green, blue")
    if k is not None and k <= 2:
        return "P(state 0)", "position in context", "position in context (dark = early, yellow = late)"
    return "PC 1 of the true values", "PC 2 of the true values", "true value, its PC 1, 2, 3 as red, green, blue"


def _finish_geometry(fig, ax, k: int, title: str) -> None:
    """Title, axis labels on every panel and the colour key of a geometry figure (one row of panels,
    limits and aspect already set), and their places. Everything is placed in inches and the page gets
    the height it needs: tight_layout and the constrained layout let the title, the panel headings
    and the key run into each other for some shapes of the point cloud."""
    cell_w, left, max_w, max_h = 2.7, 0.3, 2.3, 2.7
    head, foot = 0.85, 0.6  # title and two-line panel headings above; x label and key below
    ratio = 1.0
    if ax[0].get_aspect() != "auto":  # equal scale on both axes
        ratio = float(np.ptp(ax[0].get_ylim()) / np.ptp(ax[0].get_xlim()))
    w = min(max_w, max_h / ratio)
    h = w * ratio
    room = max(h, 1.3)  # a flat panel is lower than its y label is long
    W, H = max(cell_w * len(ax) + 0.1, 6.5), head + room + foot
    fig.set_size_inches(W, H)
    for i, a in enumerate(ax):
        x0 = (W - cell_w * len(ax)) / 2 + i * cell_w + left + (max_w - w) / 2
        a.set_position([x0 / W, (foot + (room - h) / 2) / H, w / W, h / H])
    fig.suptitle(title, fontsize=10, y=1 - 0.1 / H, va="top")
    x, y, colour = axis_key(k)
    for a in ax:
        a.set_xlabel(x, fontsize=7)
        a.set_ylabel(y, fontsize=7)
    fig.supxlabel(f"one point per context; colour: {colour}", fontsize=8, y=0.1 / H, va="bottom")


def _gt_size(true) -> float:
    """Larger markers for ground truth with few distinct belief states (e.g. RRXOR)."""
    return 14.0 if len(np.unique(np.round(true, 6), axis=0)) < 200 else 2.0


def _resolve_layer(saved, layer) -> str:
    saved = [str(s) for s in saved]
    numeric = [s for s in saved if s.isdigit()]
    name = max(numeric, key=int) if str(layer) == "final" and numeric else str(layer)
    if name not in saved:
        raise KeyError(f"layer '{layer}' has no snapshots; saved layers: {saved}")
    return name


def plot_geometry(run: Path, target: str = "belief", layer: str = "concat", member: int = 0, n: int = 8):
    run = Path(run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    ctx = int(cfg["data"]["ctx_len"])
    files = sorted((run / "snapshots").glob("step_*.npz"))
    if not files:
        raise FileNotFoundError("no snapshots yet")
    steps = np.array([int(f.stem.split("_")[1]) for f in files])
    # choose n checkpoints spread evenly in log(step)
    want = np.unique(np.round(np.geomspace(1, max(1, steps.max()), n - 1)).astype(int))
    pick = [0] + [int(np.argmin(np.abs(steps - w))) for w in want]
    pick = sorted(set(pick))
    snaps = [np.load(files[i], allow_pickle=False) for i in pick]
    lname = _resolve_layer(snaps[0]["layers"], layer)
    key_true, key_pred = f"true/{target}", f"pred/{lname}/{target}"
    if key_true not in snaps[0]:
        opts = sorted(k[5:] for k in snaps[0].files if k.startswith("true/"))
        raise KeyError(f"target '{target}' not in snapshots; available: {opts}")
    cols = len(snaps) + 1
    fig, ax = plt.subplots(1, cols)
    true = snaps[0][key_true].astype(float)
    pos = (snaps[0]["rows"] % ctx).astype(float)
    t2, _, col, rgb = _project(true, true, pos)
    kw = dict(s=2, linewidths=0)
    ax[0].scatter(t2[:, 0], t2[:, 1], c=col, cmap=None if rgb else "viridis", **{**kw, "s": _gt_size(true)})
    ax[0].set_title("ground truth", fontsize=9)
    for j, sn in enumerate(snaps, start=1):
        pred = sn[key_pred][member].astype(float)
        _, p2, col, rgb = _project(true, pred, pos)
        ax[j].scatter(p2[:, 0], p2[:, 1], c=col, cmap=None if rgb else "viridis", **kw)
        ax[j].set_title(f"step {int(sn['step']):,}", fontsize=9)
    lim_x = (t2[:, 0].min(), t2[:, 0].max())
    lim_y = (t2[:, 1].min(), t2[:, 1].max())
    pad = lambda lo, hi: (lo - 0.1 * (hi - lo + 1e-9), hi + 0.1 * (hi - lo + 1e-9))
    for a in ax:
        a.set_xlim(*pad(*lim_x))
        a.set_ylim(*pad(*lim_y))
        a.set_xticks([])
        a.set_yticks([])
        a.set_aspect("equal" if rgb else "auto")
    where = "all layers concatenated" if lname == "concat" else f"layer {lname}"
    _finish_geometry(fig, ax, true.shape[1], f"{config_label(cfg)}\n'{target}' probed from {where}, member {member}")
    path = run / f"geometry_{target}_{lname}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_layers(run: Path, target: str = "belief", step: int | None = None, member: int = 0):
    """One checkpoint (default: the last), probed from each saved layer side by side, with
    the held-out R^2 of each probe. Shows where in the network the geometry lives."""
    run = Path(run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    ctx = int(cfg["data"]["ctx_len"])
    files = sorted((run / "snapshots").glob("step_*.npz"))
    if not files:
        raise FileNotFoundError("no snapshots yet")
    steps = np.array([int(f.stem.split("_")[1]) for f in files])
    i = len(files) - 1 if step is None else int(np.argmin(np.abs(steps - step)))
    sn = np.load(files[i], allow_pickle=False)
    st = int(sn["step"])
    if f"true/{target}" not in sn:
        opts = sorted(k[5:] for k in sn.files if k.startswith("true/"))
        raise KeyError(f"target '{target}' not in snapshots; available: {opts}")
    layers = [str(l) for l in sn["layers"]]
    r2 = {r["layer"]: r["value"] for r in load_metrics(run)
          if r["metric"] == "r2" and r["target"] == target and r["step"] == st and r["member"] == member}
    true = sn[f"true/{target}"].astype(float)
    pos = (sn["rows"] % ctx).astype(float)
    t2, _, col, rgb = _project(true, true, pos)
    cols = len(layers) + 1
    fig, ax = plt.subplots(1, cols)
    kw = dict(s=2, linewidths=0, cmap=None if rgb else "viridis")
    ax[0].scatter(t2[:, 0], t2[:, 1], c=col, **{**kw, "s": _gt_size(true)})
    ax[0].set_title("ground truth", fontsize=9)
    for j, l in enumerate(layers, start=1):
        _, p2, _, _ = _project(true, sn[f"pred/{l}/{target}"][member].astype(float), pos)
        ax[j].scatter(p2[:, 0], p2[:, 1], c=col, **kw)
        name = "concat" if l == "concat" else ("embeddings" if l == "0" else f"after block {l}")
        ax[j].set_title(f"{name}\nR² = {r2[l]:.3f}" if l in r2 else name, fontsize=9)
    pad = lambda lo, hi: (lo - 0.1 * (hi - lo + 1e-9), hi + 0.1 * (hi - lo + 1e-9))
    for a in ax:
        a.set_xlim(*pad(t2[:, 0].min(), t2[:, 0].max()))
        a.set_ylim(*pad(t2[:, 1].min(), t2[:, 1].max()))
        a.set_xticks([])
        a.set_yticks([])
        a.set_aspect("equal" if rgb else "auto")
    _finish_geometry(fig, ax, true.shape[1], f"{config_label(cfg)}\n'{target}' at step {st:,} by layer, member {member}")
    path = run / f"layers_{target}_step{st}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("run")
    c.add_argument("--target", default=None)
    g = sub.add_parser("geometry")
    g.add_argument("run")
    g.add_argument("--target", default="belief")
    g.add_argument("--layer", default="concat", help="concat, final, or a layer index (0 = embeddings)")
    g.add_argument("--member", type=int, default=0)
    g.add_argument("--n", type=int, default=8)
    y = sub.add_parser("layers")
    y.add_argument("run")
    y.add_argument("--target", default="belief")
    y.add_argument("--step", type=int, default=None, help="checkpoint (default: last)")
    y.add_argument("--member", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "curves":
        print(plot_curves(a.run, a.target))
    elif a.cmd == "geometry":
        print(plot_geometry(a.run, a.target, a.layer, a.member, a.n))
    else:
        print(plot_layers(a.run, a.target, a.step, a.member))


if __name__ == "__main__":
    main()
