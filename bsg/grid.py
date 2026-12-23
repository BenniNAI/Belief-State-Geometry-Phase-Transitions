"""One type of graph for many runs at once.

    python -m bsg.grid all docs/5-factor                  # every graph type the runs have
    python -m bsg.grid loss docs/5-factor                 # -> docs/5-factor/grids/loss.png
    python -m bsg.grid dimension docs/5-factor/gap docs/5-factor/escape/2B --out docs/5-factor/grids
    python -m bsg.grid layers_factors docs/5-factor       # -> docs/5-factor/grids/layers_factors.png
    python -m bsg.grid --list docs/5-factor               # graph types available there

Folders are searched for runs (folders with config.yaml and metrics.csv), so this works on the
exported folders in docs/ as well as on runs/. Two kinds of grid:

  panels   drawn from metrics.csv, one panel per run, with shared axes and the same colour for a
           curve in every run; every panel has its own axis labels and key: the panels of curves.png,
             loss       excess loss and predicted plateau heights
             refs       KL to each reference predictor
             targets    probe R^2 by target, all layers concatenated
             probes     probe R^2 per layer for one target (--target)
             dimension  number of PCs for 95% of the variance, per layer
             overlap    subspace overlap of factors / sources, final layer
  images   any other figure saved in the run folders, e.g. layers_factors, geometry_belief_concat,
           pca_geometry, loglinear_probes: the existing PNGs tiled without rescaling (a sharper
           grid needs sharper run figures), each under its run's label; figures whose axes and
           colours need explaining get a key under the title (image_key). A
           `_step<N>` suffix is ignored, the latest step is used. New per-run figures need no code here.

Runs are labelled by their factors, parameters and epsilon (bsg.labels), not by folder.
Runs without the data or the figure are left out and named in the output. The CEV grid of the
residual stream (and its animation) is drawn by scripts/paper5_pca_geometry.py --grid-only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.textpath import text_to_path  # noqa: E402
from PIL import Image  # noqa: E402  (a dependency of matplotlib)

from .labels import run_labels, two_lines  # noqa: E402
from .plot import PANELS, axis_key, default_target, load_run  # noqa: E402

GRID_DIR = "grids"
DPI = 300  # of panel grids; image grids keep every pixel of the figures they tile
ZERO = 1e-12  # KLs below this are zero up to rounding (e.g. the factored gap at eps = 0)
_STEP = re.compile(r"_step(\d+)$")


def _natural(text: str) -> list:
    """Sort key with numbers by value: b1.25 < b1.5 < b2 < b10."""
    return [(0, float(t), "") if re.fullmatch(r"\d+(\.\d+)?", t) else (1, 0.0, t)
            for t in re.split(r"(\d+(?:\.\d+)?)", text) if t]


def find_runs(roots) -> list[Path]:
    """Run folders at or below the given folder(s), in natural order, without duplicates."""
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    runs: list[Path] = []
    for root in map(Path, roots):
        if not root.is_dir():
            raise FileNotFoundError(f"no folder {root}")
        found = {m.parent for m in root.rglob("metrics.csv") if (m.parent / "config.yaml").exists()}
        runs += [r for r in sorted(found, key=lambda r: _natural(r.relative_to(root).as_posix())) if r not in runs]
    return runs


def run_paths(runs: list[Path]) -> list[str]:
    """Each run's path below the folder all runs share, for messages (figures use bsg.labels)."""
    paths = [Path(r).resolve() for r in runs]
    base = Path(os.path.commonpath([p.parent for p in paths]))
    return [p.relative_to(base).as_posix() for p in paths]


def figures(run: Path) -> dict[str, Path]:
    """{graph type: PNG} of a run folder; of several steps of one type, the latest."""
    best: dict[str, tuple[int, Path]] = {}
    for p in Path(run).glob("*.png"):
        m = _STEP.search(p.stem)
        kind, step = (p.stem[:m.start()], int(m.group(1))) if m else (p.stem, -1)
        if kind not in best or step > best[kind][0]:
            best[kind] = (step, p)
    return {k: p for k, (_, p) in best.items()}


def available(runs: list[Path]) -> list[str]:
    """Graph types that can be drawn: all panels, then the figures found in the run folders
    (without curves.png, whose panels have grids of their own)."""
    return list(PANELS) + sorted({k for r in runs for k in figures(r)} - {"curves"} - set(PANELS))


def _save(fig, out: Path, dpi: float) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def _fit_log_y(axs) -> None:
    """Fit a log y axis to everything drawn except values that are zero up to rounding; a reference
    predictor with zero KL would otherwise stretch the axis by many decades."""
    vals = np.concatenate([np.asarray(ln.get_ydata(), dtype=float) for a in axs for ln in a.get_lines()])
    vals = vals[np.isfinite(vals) & (vals > ZERO)]
    if len(vals):
        for a in axs:
            a.set_ylim(vals.min() / 2, vals.max() * 2)


def _report_skipped(kind: str, skipped: list[str]) -> None:
    if skipped:
        print(f"  {kind}: left out {len(skipped)} run(s) without it: {', '.join(skipped)}")


def grid_panels(runs, kind: str, out: str | Path, target: str | None = None, ncols: int = 4,
                free_y: bool = False, data: list[dict] | None = None, dpi: int = DPI) -> Path | None:
    """One panel of curves.png (a key of bsg.plot.PANELS) for every run. Axes are shared, so heights
    compare across runs; free_y gives each run its own y axis. `data`: load_run of every run, if
    already loaded. Returns None if no run has the data."""
    draw, keys_of = PANELS[kind]
    runs = [Path(r) for r in runs]
    data = data if data is not None else [load_run(r) for r in runs]
    found, skipped = [], []
    for d, label, path in zip(data, run_labels(runs), run_paths(runs) if runs else []):
        keys = keys_of(d, target)
        (found.append((d, label, keys)) if keys else skipped.append(path))
    _report_skipped(kind, skipped)
    if not found:
        return None
    keys = sorted({k for _, _, ks in found for k in ks},
                  key=lambda k: (k == "concat", _natural(k)))  # one colour per curve in all panels
    ncols = min(ncols, len(found))
    nrows = int(np.ceil(len(found) / ncols))
    fig, axs = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=not free_y)
    title, targets = "", set()
    for a, (d, label, _) in zip(axs.flat, found):
        draw(a, d, target, keys)
        targets.add(target or default_target(d["struct"]))
        title = a.get_title()
        a.set_title(two_lines(label), fontsize=8.5)
        a.tick_params(labelbottom=True, labelleft=True, labelsize=8)  # shared axes hide them on inner panels
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(7.5)
        a.grid(alpha=0.25, lw=0.6)
        zero = [k for k, v in d["ref"].items() if not k.startswith("_") and k != "bayes" and v["mean"] < ZERO]
        if kind == "loss" and zero:
            a.text(0.03, 0.04, f"not drawn (KL = 0): {', '.join(zero)}", transform=a.transAxes, fontsize=7, color="#555")
    if axs[0, 0].get_yscale() == "log":
        drawn = list(axs.flat[:len(found)])
        for group in ([[a] for a in drawn] if free_y else [drawn]):
            _fit_log_y(group)
    if kind == "probes" and len(targets) > 1:  # each run is drawn with its own default target
        title = "Linear probe for " + " or ".join(f"'{t}'" for t in sorted(targets)) + " (the run's default target)"
    for a in axs.flat[len(found):]:
        a.axis("off")
    _layout_panels(fig, axs, len(found))
    fig.suptitle(title, fontsize=11, y=1 - 0.15 / fig.get_figheight())
    return _save(fig, Path(out), dpi)


def _layout_panels(fig, axs, n: int) -> None:
    """Place the first n panels on a page that leaves room for the axis labels of each and, below
    its x label, for a key of the curves it shows. All sizes are in inches."""
    nrows, ncols = axs.shape
    ax_w, ax_h, left, right, head, title, xlabel, line = 3.2, 2.3, 0.75, 0.15, 0.4, 0.42, 0.45, 0.15
    rows = [[a for a in axs[r] if a in axs.flat[:n]] for r in range(nrows)]
    keys = {}
    for a in axs.flat[:n]:
        entries = sorted(zip(*a.get_legend_handles_labels()), key=lambda e: (
            e[1].startswith("layer concat"), not e[1].startswith("model"), _natural(e[1])))
        cols = 3 if max((len(name) for _, name in entries), default=0) <= 16 else 2
        keys[a] = (entries, cols, int(np.ceil(len(entries) / cols)))
    key_h = [line * max(keys[a][2] for a in row) + 0.15 for row in rows]
    W = max(ncols * (left + ax_w + right), 6.5)
    H = head + sum(title + ax_h + xlabel + k for k in key_h)
    fig.set_size_inches(W, H)
    x0 = (W - ncols * (left + ax_w + right)) / 2
    top = H - head
    for row, k in zip(rows, key_h):
        for c, a in enumerate(row):
            a.set_position([(x0 + c * (left + ax_w + right) + left) / W, (top - title - ax_h) / H, ax_w / W, ax_h / H])
            entries, cols, _ = keys[a]
            # centred under the panel and its y label
            a.legend([h for h, _ in entries], [name for _, name in entries], loc="upper center", ncol=cols,
                     bbox_to_anchor=(0.5 - 0.25 / ax_w, -xlabel / ax_h), borderaxespad=0, borderpad=0.1, fontsize=6.5,
                     frameon=False, handlelength=1.6, columnspacing=1.0, labelspacing=0.3)
        top -= title + ax_h + xlabel + k


def image_key(kind: str, runs) -> list[str]:
    """What the axes and colours of a tiled figure mean, for the types that do not say it in the
    figure itself: one line per paragraph, [] for the others."""
    if kind == "pca_geometry":
        return ["(a) Rows: factors F0, F1, ... (colours as in (d) and (e)). Every point is one context; x and y are the "
                "two plane coordinates of that factor's belief (Mess3: belief triangle; Bloch Walk: its disc "
                "coordinates). Columns: exact belief, belief read linearly from the activations, belief read from the "
                "factor's 2 vary-one PCs.", "(b)-(e) have their own axis labels and keys."]
    m = re.fullmatch(r"layers_(.+)|geometry_(.+)_[^_]+", kind)
    if not m:
        return []
    target = m.group(1) or m.group(2)
    texts = []
    for run in runs:
        proc = json.load(open(Path(run) / "process.json"))
        x, y, colour = axis_key(_target_dim(proc, target))
        texts.append(f"Every point is one context.  x: {x}.  y: {y}.  Colour: {colour}.")
    columns = ("the linear probe's prediction from the named layer (concat: all layers together), with its held-out R²"
               if m.group(1) else "the linear probe's prediction at the given training step")
    return list(dict.fromkeys(texts)) + [f"Panels of a run: the exact value (ground truth), then {columns}.",
                                         "All panels of a run share axes and colours."]


def _target_dim(proc: dict, target: str) -> int | None:
    """Length of a belief target, None if it is not known from process.json."""
    dims = proc.get("structure", {}).get("factor_dims") or []
    if target == "belief":
        return proc.get("n_states")
    if target == "factors":
        return sum(dims) or None
    m = re.fullmatch(r"factor(\d+)", target)
    return dims[int(m.group(1))] if m and int(m.group(1)) < len(dims) else None


def fit_headings(labels: list[str], width: float, size: float = 10) -> tuple[list[str], float]:
    """The bold headings and their font size so that each fits into `width` points: on one line if all
    of them fit, else with epsilon on a second line, and smaller if that is still too wide."""
    font = FontProperties(weight="bold", size=size)

    def widest(texts):
        return max(text_to_path.get_text_width_height_descent(line, font, False)[0]
                   for t in texts for line in t.split("\n"))

    if widest(labels) <= width:
        return labels, size
    labels = [two_lines(t) for t in labels]
    return labels, size * min(1.0, width / widest(labels))


def grid_images(runs, kind: str, out: str | Path, ncols: int | None = None) -> Path | None:
    """The saved figure `kind` (see `figures`) of every run, tiled pixel for pixel. ncols defaults
    to 1 for wide strips and 2-4 for narrower figures. Returns None if no run has the figure."""
    runs = [Path(r) for r in runs]
    found, shown, skipped = [], [], []
    for run, label, path in zip(runs, run_labels(runs), run_paths(runs) if runs else []):
        p = figures(run).get(kind)
        if p:
            found.append((np.asarray(Image.open(p).convert("RGB")), label))
            shown.append(run)
        else:
            skipped.append(path)
    _report_skipped(kind, skipped)
    if not found:
        return None
    aspect = float(np.median([im.shape[1] / im.shape[0] for im, _ in found]))
    ncols = min(ncols or (1 if aspect > 4.5 else 2 if aspect > 1.4 else 4), len(found))
    nrows = int(np.ceil(len(found) / ncols))
    cell = max(im.shape[1] for im, _ in found)  # pixels
    dpi = cell * ncols / 14.0  # the figure is 14 inches wide, so text keeps its size relative to the tiles
    key = [line for text in image_key(kind, shown) for line in textwrap.wrap(text, 165)]
    headings, size = fit_headings([label for _, label in found], 0.94 * 72 * cell / dpi)
    head = round((0.5 + 0.18 * len(key)) * dpi)
    label_h = round((0.45 if any("\n" in t for t in headings) else 0.3) * dpi)
    heights = [max(im.shape[0] for im, _ in found[r * ncols:(r + 1) * ncols]) + label_h for r in range(nrows)]
    W, H = cell * ncols, sum(heights) + head
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    fig.suptitle(kind, fontsize=13, y=1 - 0.12 * dpi / H)
    if key:
        fig.text(0.5, 1 - 0.42 * dpi / H, "\n".join(key), ha="center", va="top", fontsize=9, linespacing=1.3, color="#333")
    for i, ((im, _), label) in enumerate(zip(found, headings)):
        r, c = divmod(i, ncols)
        top = H - head - sum(heights[:r])  # upper edge of the cell, in pixels from the bottom
        fig.figimage(im, c * cell + (cell - im.shape[1]) // 2, top - label_h - im.shape[0], origin="upper")
        fig.text((c + 0.5) / ncols, (top - label_h / 2) / H, label, ha="center", va="center",
                 fontsize=size, weight="bold")
    return _save(fig, Path(out), dpi)


def make_grids(roots, kinds=("all",), out: str | Path | None = None, target: str | None = None,
               ncols: int | None = None, free_y: bool = False, dpi: int = DPI) -> list[Path]:
    """Grids of the given graph types ("all": every available one) for all runs below `roots`,
    written to `out` (default <root>/grids). Returns the files written."""
    roots = [Path(roots)] if isinstance(roots, (str, Path)) else [Path(r) for r in roots]
    if out is None and len(roots) > 1:
        raise ValueError("several folders given: say where the grids go with --out")
    out = Path(out) if out is not None else roots[0] / GRID_DIR
    runs = find_runs(roots)
    if not runs:
        raise FileNotFoundError(f"no runs (config.yaml + metrics.csv) under {', '.join(map(str, roots))}")
    have = available(runs)
    kinds = have if "all" in kinds else list(kinds)
    unknown = [k for k in kinds if k not in have and not any(k in figures(r) for r in runs)]
    if unknown:
        raise ValueError(f"no graph type {', '.join(unknown)} here; available: {', '.join(have)}")
    data = [load_run(r) for r in runs] if any(k in PANELS for k in kinds) else None
    written = []
    for kind in kinds:
        suffix = f"_{target}" if kind == "probes" and target else ""
        path = out / f"{kind}{suffix}.png"
        if kind in PANELS:
            path = grid_panels(runs, kind, path, target, ncols or 4, free_y, data, dpi)
        else:
            path = grid_images(runs, kind, path, ncols)
        if path:
            written.append(path)
            print(path)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", nargs="?", default="all", help="graph type, or all")
    ap.add_argument("dirs", nargs="+", help="run folders, or folders to search for runs")
    ap.add_argument("--out", default=None, metavar="DIR", help="default: <dir>/grids")
    ap.add_argument("--target", default=None, help="probe target for `probes` (default: factors or belief)")
    ap.add_argument("--ncols", type=int, default=None)
    ap.add_argument("--free-y", action="store_true", help="own y axis per run (panels)")
    ap.add_argument("--dpi", type=int, default=DPI, help=f"resolution of panel grids (default {DPI})")
    ap.add_argument("--list", action="store_true", help="only print the available graph types")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(available(find_runs(a.dirs))))
        return
    make_grids(a.dirs, [a.kind], a.out, a.target, a.ncols, a.free_y, a.dpi)


if __name__ == "__main__":
    main()
