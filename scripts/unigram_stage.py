"""Does the early minimum of KL(unigram || model) come from predicting token frequencies only?

    python scripts/unigram_stage.py runs/paper5_unigram              # every run below a folder
    python scripts/unigram_stage.py runs/paper5_noise/eps0.5         # an older run, from its weights
    python scripts/unigram_stage.py docs/5-factor --plot-only        # redraw from unigram_stage.csv, no torch

Reads the metrics of bsg.unigram (runs trained with eval.unigram_stage: true). Other runs need
their weight checkpoints (checkpoints/step_*.pt): the same quantities are then computed from the
weights on a fresh evaluation set (--sequences), at the checkpoints that have weights. Prints a
table, writes RUN/unigram_stage.png (seeds thin, mean bold) and its curves RUN/unigram_stage.csv, and
copies both to the run's folder in --docs if it has been exported there (bsg.export). Exported runs without weights
(docs/5-factor/...) get a table from their saved KLs only: `pos 0` and an approximate signal.

How to read it, at the minimum of KL(unigram || model):
  ctx dep     share of that KL which is context dependence (mean KL(g || m)) rather than a wrong
              context-free output. Near 0: the output is the same whatever the context.
  signal      useful context dependence, 0 = none, 1 = Bayes. Clearly above 0: the minimum is a
              balance between a falling error and beginning context use, not a stage.
  slope       of the model's log-probabilities on log token frequency: 0 = uniform output,
              1 = frequencies learned. Undefined (-) if all tokens are equally frequent: such a run
              cannot tell "frequencies learned" from "nothing learned".
  pos 0       KL(unigram || model) at position 0 relative to the mean over positions (BOS runs).
              Position 0 has no context, so near 1 means the error is the same without context.
  counting    KL(unigram || tokens counted so far): the error of a model that simply counts.
  corr recent correlation, over tokens, of the model's remaining error log g - log u with the error
              of the token frequencies in the batches since the previous checkpoint. Clearly above 0:
              the model follows the sampling fluctuations of recent batches.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bsg.labels import run_label  # noqa: E402
from bsg.processes import build_process  # noqa: E402

try:
    import torch

    from bsg.beliefs import TorchProcess, align, n_tokens_for  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from bsg.unigram import UnigramStage  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None  # --plot-only does not need it
from paper5_loglinear_probes import docs_index, run_name  # noqa: E402

SHOW = [0, 10, 30, 50, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 10000]
COLORS = {"total": "#257de0", "static": "#f47230", "context": "#00b894", "uniform": "#f2a600"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def from_metrics(run: Path) -> dict:
    """Arrays (checkpoint, member) of a run trained with eval.unigram_stage."""
    want = {("kl", "unigram"): "total", ("kl", "uniform"): "uniform", ("unigram_static", ""): "static",
            ("context_dependence", ""): "context", ("context_signal", ""): "signal", ("unigram_slope", ""): "slope"}
    d = defaultdict(dict)
    with open(run / "metrics.csv") as f:
        for r in csv.DictReader(f):
            if (r["metric"], r["target"]) in want:
                d[want[r["metric"], r["target"]]][int(r["step"]), int(r["member"])] = float(r["value"])
    z = np.load(run / "unigram_stage.npz")
    steps, members = z["steps"], range(z["counts"].shape[1])
    out = {k: np.array([[v[int(s), m] for m in members] for s in steps]) for k, v in d.items()}
    out["steps"] = steps
    out["pos0"] = pos0(run, np.load(run / "per_position.npz"))
    out.update(count_errors(z))
    return out


def from_kls(run: Path) -> dict:
    """What the saved KLs alone say (per_position.npz, reference.json). With u = unigram, b = Bayes:
        A = Σ_x (b - u)(log m - log u) = KL(b||u) + KL(u||m) - KL(b||m)   (averaged over contexts)
    exactly, which is 0 without useful context dependence and about 2 KL(b||u) for m = b."""
    z = np.load(run / "per_position.npz")
    U = json.load(open(run / "reference.json"))["unigram"]["mean"]
    total, kb = z["kl/unigram"].mean(-1), z["kl/bayes"].mean(-1)
    return {"steps": z["steps"], "total": total, "signal": (U + total - kb) / (2 * U), "pos0": pos0(run, z)}


def pos0(run: Path, z) -> np.ndarray:
    """KL(unigram || model) at the context-free position 0, relative to the mean over positions."""
    kl = z["kl/unigram"]
    bos = yaml.safe_load(open(run / "config.yaml"))["data"]["bos"]
    return kl[..., 0] / kl.mean(-1) if bos else np.full(kl.shape[:2], np.nan)


def count_errors(z) -> dict:
    """KL(unigram || cumulative token counts), and the correlation of the model's context-free
    error with the count error of the batches since the previous checkpoint."""
    u, counts, l = z["unigram"], z["counts"].astype(float), z["mean_logp"].astype(float).mean(2)
    S, E, _ = counts.shape
    floor, corr = np.full((S, E), np.nan), np.full((S, E), np.nan)
    for s in range(1, S):
        for e in range(E):
            c, w = counts[s, e], counts[s, e] - counts[s - 1, e]
            if (c > 0).all():
                floor[s, e] = np.sum(u * np.log(u / (c / c.sum())))
            if (w > 0).all() and not np.allclose(l[s, e], np.log(u)):
                corr[s, e] = np.corrcoef(np.log(w / w.sum()) - np.log(u), l[s, e] - np.log(u))[0, 1]
    return {"floor": floor, "corr": corr}


@torch.no_grad() if torch else (lambda f: f)
def from_weights(run: Path, n_seq: int, device, chunk: int = 256) -> dict:
    """The same arrays (without token counts) from saved weights."""
    cfg = yaml.safe_load(open(run / "config.yaml"))
    tp = TorchProcess(build_process(cfg["process"]), device)
    bos, ctx, E = bool(cfg["data"]["bos"]), int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"])
    g = torch.Generator(device=tp.device).manual_seed(cfg["seed"] + 20_000)
    tokens = tp.sample(n_seq, n_tokens_for(ctx, bos), generator=g)
    inputs, _, sl = align(tokens, bos, tp.V)
    pb = torch.cat([tp.predict(tp.filter(t))[:, sl].clamp_min(0) for t in tokens.split(chunk)])
    pb /= pb.sum(-1, keepdim=True)
    u = tp.predict(tp.eta0)
    u = u / u.sum()
    unequal = bool((u * tp.V - 1).abs().max() > 1e-9)
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tp.V + int(bos), tp.V, ctx, E).to(device).eval()
    out = defaultdict(list)
    for ck in sorted((run / "checkpoints").glob("step_*.pt")):
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        stage = UnigramStage(u, E, ctx)
        for x, p in zip(inputs.split(chunk), pb.split(chunk)):
            stage.update(torch.log_softmax(model(x.expand(E, -1, -1)).double(), -1), p)
        r = stage.result()
        out["steps"].append(int(state["step"]))
        out["static"].append(r["static"].mean(-1).cpu().numpy())
        out["context"].append(r["context"].mean(-1).cpu().numpy())
        out["total"].append(out["static"][-1] + out["context"][-1])
        out["signal"].append(r["signal"].cpu().numpy())
        if bos:
            out["pos0"].append((r["static"] + r["context"])[:, 0].cpu().numpy() / out["total"][-1])
        if unequal:
            out["slope"].append(r["slope"].cpu().numpy())
            out["uniform"].append((-np.log(tp.V) - r["mean_logp"].mean((1, 2))).cpu().numpy())
    return {k: np.array(v) for k, v in out.items()}


def report(run: Path, d: dict) -> None:
    steps, total = d["steps"], d["total"]
    i_min = int(total.mean(1).argmin())
    rows = sorted({int(np.abs(steps - s).argmin()) for s in SHOW if s <= steps[-1] * 1.05} | {i_min})
    col = lambda k, i, f: "-" if k not in d or np.isnan(d[k][i]).all() else format(np.nanmean(d[k][i]), f)
    print(f"\n{run} ({total.shape[1]} seeds, mean)")
    print(f"{'step':>7} {'KL(uni|m)':>10} {'ctx dep':>8} {'pos 0':>6} {'signal':>7} {'slope':>6} {'KL(unif|m)':>10} "
          f"{'counting':>9} {'corr recent':>11}")
    for i in rows:
        dep = f"{(d['context'][i] / total[i]).mean():.1%}" if "context" in d else "-"
        print(f"{steps[i]:>7} {total[i].mean():>10.2e} {dep:>8} {col('pos0', i, '.2f'):>6} {col('signal', i, '.3f'):>7} {col('slope', i, '.3f'):>6} "
              f"{col('uniform', i, '.2e'):>10} {col('floor', i, '.1e'):>9} {col('corr', i, '.2f'):>11}"
              + ("   <- minimum" if i == i_min else ""))


def plot(run: Path, d: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.maximum(d["steps"], 0.5)  # step 0 on a log axis
    x_min = x[d["total"].mean(1).argmin()]
    panels = 3 if "slope" in d else 2
    fig, ax = plt.subplots(1, panels, figsize=(5.2 * panels, 4.3), layout="constrained")

    def line(a, key, color, label=None):
        for m in range(d[key].shape[1]):
            a.plot(x, d[key][:, m], color=color, lw=0.8, alpha=0.4)
        a.plot(x, d[key].mean(1), color=color, lw=2, label=label)

    if "uniform" in d:
        line(ax[0], "uniform", COLORS["uniform"], "KL(uniform ‖ model)")
    line(ax[0], "total", COLORS["total"], "KL(unigram ‖ model)")
    line(ax[0], "static", COLORS["static"], "  part: wrong context-free output")
    line(ax[0], "context", COLORS["context"], "  part: context dependence")
    if "floor" in d:
        ax[0].plot(x, d["floor"].mean(1), color=MUTED, lw=1.5, ls=(0, (6, 4)), label="a model that counts tokens")
    ax[0].set(yscale="log", ylabel="nats/token", title="Distance to unigram and its two parts")
    ax[0].legend(fontsize=8, frameon=False)
    if "slope" in d:
        line(ax[1], "slope", COLORS["total"])
        ax[1].set(ylim=(-0.3, 1.3), ylabel="slope of log m on log frequency", title="Are the frequencies learned?")
        for v, t in ((0, "0: uniform output"), (1, "1: token frequencies")):
            ax[1].axhline(v, color=MUTED, lw=1.5, ls=(0, (6, 4)))
            ax[1].text(0.02, v + 0.03, t, color=MUTED, fontsize=8, transform=ax[1].get_yaxis_transform())
    line(ax[-1], "signal", COLORS["total"])
    for v, t in ((0, "0: none"), (1, "1: Bayes")):
        ax[-1].axhline(v, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax[-1].text(0.02, v + 0.03, t, color=MUTED, fontsize=8, transform=ax[-1].get_yaxis_transform())
    ax[-1].set(ylim=(-0.3, 1.3), ylabel="context signal", title="Is the context used?")
    for a in ax:
        a.set(xscale="log", xlabel="step")
        a.axvline(x_min, color=INK, lw=1)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{run_label(run)}\nvertical line = minimum of KL(unigram ‖ model)", fontsize=10, color=INK)
    path = run / "unigram_stage.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def save_csv(run: Path, d: dict) -> Path:
    """The curves of the figure: one row per checkpoint and seed."""
    keys = [k for k in d if k != "steps"]
    path = run / "unigram_stage.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "member", *keys])
        for i, s in enumerate(d["steps"]):
            w.writerows([s, m, *(f"{d[k][i, m]:.6g}" for k in keys)] for m in range(d["total"].shape[1]))
    return path


def load_csv(run: Path) -> dict:
    """The arrays (checkpoint, member) written by save_csv."""
    with open(run / "unigram_stage.csv") as f:
        rows = list(csv.DictReader(f))
    steps = sorted({int(r["step"]) for r in rows})
    n = len({r["member"] for r in rows})
    rows.sort(key=lambda r: (int(r["step"]), int(r["member"])))
    d = {k: np.array([float(r[k]) for r in rows]).reshape(len(steps), n) for k in rows[0] if k not in ("step", "member")}
    return {"steps": np.array(steps), **d}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders, or folders to search for runs")
    ap.add_argument("--sequences", type=int, default=4096, help="evaluation sequences when reading weights")
    ap.add_argument("--from-weights", action="store_true", help="recompute even if the metrics were recorded")
    ap.add_argument("--docs", type=Path, default=ROOT / "docs", help="where exported runs are looked up")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--plot-only", action="store_true", help="redraw from unigram_stage.csv")
    a = ap.parse_args(argv)
    if torch is None and not a.plot_only:
        raise ImportError("computing needs torch (--plot-only does not)")
    device = None if a.plot_only else torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    runs = []
    for p in a.runs:
        runs += [p] if (p / "config.yaml").exists() else sorted(c.parent for c in p.rglob("config.yaml"))
    if not runs:
        raise SystemExit("no runs found")
    index = docs_index(a.docs) if a.docs.is_dir() else {}
    for run in runs:
        if a.plot_only:
            if (run / "unigram_stage.csv").exists():
                print(f"wrote {plot(run, load_csv(run))}")
            continue
        if (run / "unigram_stage.npz").exists() and not a.from_weights:
            d = from_metrics(run)
        elif any((run / "checkpoints").glob("step_*.pt")):
            d = from_weights(run, a.sequences, device)
        elif (run / "per_position.npz").exists():
            report(run, from_kls(run))
            print("  from saved KLs only (no weights here): no plot")
            continue
        else:
            print(f"\n{run}: skipped (no metrics)")
            continue
        report(run, d)
        files = [plot(run, d), save_csv(run, d)]
        dest = index.get(run_name(run))
        if dest is not None and dest.resolve() != run.resolve():
            for f in files:
                shutil.copy2(f, dest / f.name)
        print(f"  wrote {files[0]}" + (f", copied to {dest}" if dest else "; no exported folder in docs/ to copy to"))


if __name__ == "__main__":
    main()
