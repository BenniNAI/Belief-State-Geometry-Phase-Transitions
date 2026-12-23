"""Is the order-1 log-linear term readable at initialisation because of the last token? (CPU is enough)

    python scripts/paper5_order1_tokens.py                    # every run in docs/5-factor with loglinear_probes.csv
    python scripts/paper5_order1_tokens.py docs/5-factor/plateau/3M docs/5-factor/0.5
    python scripts/paper5_order1_tokens.py --plot-only
    python scripts/paper5_order1_tokens.py --stages          # GPU machine: per stage and checkpoint (below)

At step 0 the order-1 probe of scripts/paper5_loglinear_probes.py (held-out R² of the order-1
coordinates ls1 from the final layer) is 0.46-0.65 in the runs with 16-27 tokens and 0.05-0.10 in
those with 243-432. The guess: with V <= d_model the untrained token embeddings are linearly
independent, so the last token is linearly readable from the untrained stream, and the last token
fixes much of the order-1 belief. This needs only each run's config: the eval set and the initial
weights are rebuilt from its seed, no checkpoints. Affine probes as in loglinear_probes (same rows,
split and ridge) from

  token          one-hot of the last token seen (BOS at position 0)
  token+pos      that and a one-hot of the position
  2 tokens+pos   one-hots of the last two tokens (each on its own, not their pair) and of the position
  init embed     the untrained model's stream before block 1 (token + position embedding)
  init final     the untrained model's final layer: step 0 of loglinear_probes.csv, as a check

to ls1 (pooled over coordinates), each factor's order-1 block (ls1:f<i>), ls2 and each pair type's
order-2 block (ls2:hmm-hmm = Mess3-Mess3, ls2:ghmm-hmm = Mess3-Bloch, ls2:ghmm-ghmm = Bloch-Bloch).
Readings:
  - token+pos ~ init final -> the step-0 R² is what the last token says about the order-1 belief,
    carried linearly by the untrained stream
  - init embed well below token+pos only where V > d_model -> random embeddings cannot hold that
    many tokens linearly, which is why the 5-factor runs start near 0

Output (--out, default docs/5-factor): order1_tokens.csv (run, V, d_model, features, target, member,
r2) and order1_tokens.png (the last token alone, the untrained embedding and final layer, and the
trained final layer at the last checkpoint from loglinear_probes.csv), order2_tokens.png (the same for
order 2, pooled and per pair type), and order1_tokens_training.png:
the order-1 R² over training (loglinear_probes.csv) for the runs with V > d_model, against the mean
order-1 log-belief given the last token, the unigram exit (kl_crossings.csv) and the minimum of
KL(last_token || model) (metrics.csv). Needs torch for computing; --plot-only works from the CSV.

--stages (needs the runs' checkpoints): the same order-1 probe at every residual stage (0 = after the
embedding, i = after block i) and every checkpoint, -> <run>/order1_stages.csv (step, member, stage,
target, value), copied to the run's docs folder; order1_tokens_training.png then also draws the
stream after the embedding and after each block. The stream after the embedding is a function of
(last token, position) only, so its R² cannot exceed the token+pos lookup (in practice the last-token
level): the curve says how fast and how far the trained embedding takes up that ceiling.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bsg.labels import factors_label, run_labels, study_label, two_lines  # noqa: E402

try:  # torch only for computing
    import torch

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_loglinear_probes import activations, anova_bases, groups_for, load_run  # noqa: E402
    from paper5_loglinear_probes import docs_index, run_name  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["run", "V", "d_model", "features", "target", "member", "r2"]
FEATURES = ["token", "token+pos", "2 tokens+pos", "init embed", "init final"]
STAGE_FIELDS = ["step", "member", "stage", "target", "value"]
DOCS = ROOT / "docs" / "5-factor"


def one_hot(idx, n):
    F = torch.zeros(len(idx), n, dtype=torch.float64, device=idx.device)
    F[torch.arange(len(idx), device=idx.device), idx] = 1.0
    return F


def token_features(ev, rows, Vin: int):
    """{name: (R, D)} one-hot codes of the last token(s) seen at each row and of its position."""
    n, L = ev.inputs.shape
    seq, pos = rows // L, rows % L
    Vin = Vin + 1  # input ids (tokens and BOS), plus one for "no token before" at position 0
    x = ev.inputs[seq, pos].long()
    xp = torch.where(pos > 0, ev.inputs[seq, (pos - 1).clamp_min(0)].long(), torch.full_like(x, Vin - 1))
    tok, prev, p = one_hot(x, Vin), one_hot(xp, Vin), one_hot(pos, L)
    return {"token": tok, "token+pos": torch.cat([tok, p], 1), "2 tokens+pos": torch.cat([tok, prev, p], 1)}


def process(run: Path, device, n_rows: int, test_frac: float, ridge: float) -> list[dict]:
    cfg, ev, tm, rows, G, P = load_run(run, device, n_rows)
    R = len(rows)
    n_tr = int(R * (1 - test_frac))
    tr, te = slice(0, n_tr), slice(n_tr, R)
    B = anova_bases(tm.shape, G.device)
    Lg = torch.log(G)
    T = {"ls1": Lg @ B[1][0], "ls2": Lg @ B[2][0]}
    groups = groups_for(B, tm)  # ls1:f<i> per factor, ls2:<pair type>
    Y = torch.cat([T["ls1"], T["ls2"]], 1)
    split = {"ls1": slice(0, T["ls1"].shape[1]), "ls2": slice(T["ls1"].shape[1], Y.shape[1])}
    feats = {k: [v] for k, v in token_features(ev, rows, tm.V + int(cfg["data"]["bos"])).items()}  # one "member" each
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tm.V + int(cfg["data"]["bos"]), tm.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    acts, _ = activations(model, ev, rows, ["0", "final"])
    feats["init embed"] = list(acts["0"])
    feats["init final"] = list(acts["final"])
    out = []
    base = dict(run=str(run.relative_to(DOCS)).replace("\\", "/") if run.is_relative_to(DOCS) else run.name,
                V=tm.V, d_model=int(cfg["model"]["d_model"]))
    for name in FEATURES:
        for e, X in enumerate(feats[name]):
            W, b0 = _fit_affine(X[tr], Y[tr], ridge)
            Yh = X[te] @ W + b0
            for k, s in split.items():
                out.append(dict(base, features=name, target=k, member=e, r2=_r2(Y[te, s], Yh[:, s])))
            for g, (k, cols) in groups.items():
                c = torch.tensor(cols, device=Y.device) + split[k].start
                out.append(dict(base, features=name, target=g, member=e, r2=_r2(Y[te][:, c], Yh[:, c])))
    return out


def step0_from_csv(run: Path):
    """Step-0 R² of ls1 from the final layer in loglinear_probes.csv (mean over members)."""
    p = run / "loglinear_probes.csv"
    if not p.exists():
        return None
    v = [float(r["value"]) for r in csv.DictReader(open(p)) if r["step"] == "0" and r["layer"] == "final"
         and r["metric"] == "r2" and r["target"] == "ls1"]
    return float(np.mean(v)) if v else None


def table(rows) -> dict:
    """{(run, features, target): mean r2 over members}, plus {run: V}."""
    d, V = {}, {}
    for r in rows:
        d.setdefault((r["run"], r["features"], r["target"]), []).append(float(r["r2"]))
        V[r["run"]] = int(r["V"])
    return {k: float(np.mean(v)) for k, v in d.items()}, V


def trained_final(run: str, docs: Path, target: str = "ls1") -> float | None:
    """R² of `target` from the final layer at the run's last checkpoint (loglinear_probes.csv, mean over
    members)."""
    p = docs / run / "loglinear_probes.csv"
    if not p.exists():
        return None
    d = {}
    for r in csv.DictReader(open(p)):
        if r["layer"] == "final" and r["metric"] == "r2" and r["target"] == target:
            d.setdefault(int(r["step"]), []).append(float(r["value"]))
    return float(np.mean(d[max(d)])) if d else None


MARKS = {"token": ("o", "#1f77b4", "mean {o} log-belief given the last token"),
         "init embed": ("x", "#ff7f0e", "before training: embedding"),
         "init final": ("D", "#7f7f7f", "before training: final layer"),
         "trained final": ("*", "#d62728", "AFTER TRAINING: final layer, last checkpoint")}
PAIR_NAMES = {"ls2": "all pairs", "ls2:ghmm-ghmm": "Bloch-Bloch", "ls2:ghmm-hmm": "Mess3-Bloch",
              "ls2:hmm-hmm": "Mess3-Mess3"}


def _scatter(ax, T, V, runs, target, docs, order, d_model):
    """One point per run and feature set for `target`; returns the V ticks used."""
    rng = np.random.default_rng(0)
    jit = {r: np.exp(rng.uniform(-0.06, 0.06)) for r in runs}  # runs with the same V side by side
    for r in runs:
        t = trained_final(r, docs, target)
        if t is not None and (r, "token", target) in T:
            T[(r, "trained final", target)] = t
    used = sorted({V[r] for r in runs if (r, "token", target) in T})
    for f, (m, c, lab) in MARKS.items():
        xs = [V[r] * jit[r] for r in runs if (r, f, target) in T]
        ys = [T[(r, f, target)] for r in runs if (r, f, target) in T]
        ax.scatter(xs, ys, marker=m, color=c, s=140 if m == "*" else 40, label=lab.format(o=order), alpha=0.9,
                   edgecolors="k" if m == "*" else None, linewidths=0.5 if m == "*" else None)
    ax.axvline(d_model, color="grey", ls=":", lw=1)
    ax.text(d_model * 1.04, 0.02, f"d_model = {d_model}", fontsize=8, color="grey")
    ax.set_xscale("log")
    ticks = sorted(set(used) | {d_model})
    ax.set_xticks(ticks)
    names = {V[r]: factors_label(yaml.safe_load(open(docs / r / "config.yaml"))["process"], params=False) for r in runs}
    ax.set_xticklabels([f"{t}\n" + names.get(t, "").replace(" + ", "\n+ ") for t in ticks], fontsize=7.5)
    ax.minorticks_off()
    ax.set_xlabel("vocabulary size V (joint tokens, log)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)


def plot(rows, path: Path, docs: Path = DOCS, d_model: int = 120) -> Path:
    """The last token alone, the untrained model, and the trained model at its last checkpoint.
    (token+pos and 2 tokens+pos stay in the CSV only.)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, V = table(rows)
    runs = sorted(V, key=lambda r: (V[r], r))
    fig, ax = plt.subplots(figsize=(9, 5))
    _scatter(ax, T, V, runs, "ls1", docs, "order-1", d_model)
    ax.set_ylabel("held-out R² of the order-1 coordinates (ls1)")
    ax.legend(fontsize=8, loc="center right", title="features (one point per run)", title_fontsize=8)
    ax.set_title("Order-1 log-linear term: the last token, the untrained model, the trained model\n"
                 + study_label([docs / r for r in runs]), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_order2(rows, path: Path, docs: Path = DOCS, d_model: int = 120) -> Path | None:
    """As `plot` for the order-2 coordinates: all pairs pooled, then each pair type (runs that have it)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, V = table(rows)
    runs = sorted(V, key=lambda r: (V[r], r))
    targets = [t for t in PAIR_NAMES if any((r, "token", t) in T for r in runs)]
    if not targets:
        return None
    fig, axs = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 5.2), sharey=True, squeeze=False)
    for a, t in zip(axs[0], targets):
        _scatter(a, T, V, runs, t, docs, "order-2", d_model)
        n = sum((r, "token", t) in T for r in runs)
        a.set_title(f"{PAIR_NAMES[t]} ({t}, {n} runs)", fontsize=9)
    axs[0][0].set_ylabel("held-out R² of the order-2 coordinates")
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False,
               title="features (one point per run)", title_fontsize=8)
    fig.suptitle("Order-2 log-linear term: the last token, the untrained model, the trained model\n"
                 + study_label([docs / r for r in runs]), fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def process_stages(run: Path, device, n_rows: int, test_frac: float, ridge: float) -> Path:
    """Order-1 R² (pooled and per factor) at every residual stage and checkpoint -> <run>/order1_stages.csv."""
    cfg, ev, tm, rows, G, P = load_run(run, device, n_rows)
    R = len(rows)
    n_tr = int(R * (1 - test_frac))
    tr, te = slice(0, n_tr), slice(n_tr, R)
    B = anova_bases(tm.shape, G.device)
    Y = torch.log(G) @ B[1][0]  # ls1; probes per column, so fitting it alone gives loglinear_probes' numbers
    groups = {g: cols for g, (k, cols) in groups_for(B, tm).items() if k == "ls1"}
    cks = sorted((run / "checkpoints").glob("step_*.pt"), key=lambda q: int(q.stem.split("_")[-1]))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tm.V + int(cfg["data"]["bos"]), tm.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    stages = [str(i) for i in range(int(cfg["model"]["n_layers"]) + 1)]
    out = []
    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        acts, _ = activations(model, ev, rows, stages)
        for e in range(model.E):
            for st in stages:
                X = acts[st][e]
                W, b0 = _fit_affine(X[tr], Y[tr], ridge)
                Yh = X[te] @ W + b0
                out.append(dict(step=step, member=e, stage=st, target="ls1", value=_r2(Y[te], Yh)))
                for g, cols in groups.items():
                    out.append(dict(step=step, member=e, stage=st, target=g, value=_r2(Y[te][:, cols], Yh[:, cols])))
        m = lambda st: np.mean([r["value"] for r in out if r["step"] == step and r["stage"] == st and r["target"] == "ls1"])
        print(f"  step {step:>8,}  ls1 R2 by stage " + " ".join(f"{m(st):.2f}" for st in stages), flush=True)
    with open(run / "order1_stages.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=STAGE_FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "order1_stages.csv"


def stage_series(run: str, docs: Path):
    """{stage: (steps, ls1 R² mean over members)} from order1_stages.csv, {} if there is none."""
    p = docs / run / "order1_stages.csv"
    if not p.exists():
        return {}
    d = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["target"] == "ls1":
            d.setdefault(r["stage"], {}).setdefault(int(r["step"]), []).append(float(r["value"]))
    return {st: (np.maximum(np.array(sorted(v)), 1), np.array([np.mean(v[k]) for k in sorted(v)]))
            for st, v in d.items()}


def probe_series(run: str, docs: Path, layer: str):
    """(steps, ls1 R² mean over members) from loglinear_probes.csv."""
    d = {}
    for r in csv.DictReader(open(docs / run / "loglinear_probes.csv")):
        if r["layer"] == layer and r["metric"] == "r2" and r["target"] == "ls1":
            d.setdefault(int(r["step"]), []).append(float(r["value"]))
    s = sorted(d)
    return np.maximum(np.array(s), 1), np.array([np.mean(d[k]) for k in s])


def kl_last_token_dip(run: str, docs: Path):
    """Step of the minimum of KL(last_token || model) in metrics.csv, None if it is at the end."""
    d = {}
    for r in csv.DictReader(open(docs / run / "metrics.csv")):
        if r["metric"] == "kl" and r["target"] == "last_token":
            d.setdefault(int(r["step"]), []).append(float(r["value"]))
    s = sorted(d)
    y = np.array([np.mean(d[k]) for k in s])
    i = int(np.argmin(y[5:])) + 5
    return s[i] if i < len(s) - 1 and y[-1] > 1.5 * y[i] else None


def plot_training(rows, path: Path, docs: Path = DOCS) -> Path | None:
    """Order-1 R² over training for the runs with V > d_model, against the mean order-1
    log-belief given the last token, the unigram exit and the dip of KL(last_token || model)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, V = table(rows)
    dm = {r["run"]: int(r["d_model"]) for r in rows}
    runs = [r for r in sorted(V, key=lambda r: (-V[r], r)) if V[r] > dm[r] and (docs / r / "loglinear_probes.csv").exists()]
    if not runs:
        return None
    cross = docs / "kl_crossings.csv"
    exits = {r["run"]: r.get("t_unigram_esc", "") for r in csv.DictReader(open(cross))} if cross.exists() else {}
    names = dict(zip(runs, run_labels([docs / r for r in runs])))
    fig, ax = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.4), sharey=True, squeeze=False)
    for a, run in zip(ax[0], runs):
        a.plot(*probe_series(run, docs, "final"), color="#d62728", lw=2, label="trained model: final layer")
        st = stage_series(run, docs)
        n = max((int(k) for k in st), default=0)
        for k in range(1, n):  # the last stage is the final layer, drawn above
            a.plot(*st[str(k)], color=plt.get_cmap("Greys")(0.35 + 0.5 * k / n), lw=1,
                   label=f"trained model: after block {k}")
        if "0" in st:
            a.plot(*st["0"], color="#ff7f0e", lw=2, label="trained model: after the embedding")
        a.plot(*probe_series(run, docs, "concat"), color="#d62728", lw=1.2, ls="--", label="trained model: all layers")
        a.axhline(T[(run, "token", "ls1")], color="#1f77b4", ls=":", lw=1.6,
                  label="mean order-1 log-belief given the last token")
        if exits.get(run):
            a.axvline(float(exits[run]), color="grey", lw=1, label="leaves the unigram phase")
        dip = kl_last_token_dip(run, docs)
        if dip:
            a.axvline(dip, color="grey", lw=1, ls="-.", label="minimum of KL(last_token ‖ model)")
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.set_title(f"{two_lines(names[run])} ({V[run]} tokens)", fontsize=9)
        a.grid(alpha=0.3)
    ax[0][0].set_ylabel("held-out R² of the order-1 coordinates (ls1)")
    ax[0][0].set_ylim(-0.05, 1.02)
    fig.suptitle("Order-1 log-belief over training, runs with more tokens than d_model", fontsize=10)
    handles = {}
    for a in ax[0]:
        for h, lab in zip(*a.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    ncol = max(1, min(len(handles), 3 * len(runs) - 1))
    nrow = -(-len(handles) // ncol)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, min(0.4, 0.045 * nrow + 0.02), 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run or docs folders with a config.yaml "
                                            "(default: every folder under --docs with loglinear_probes.csv)")
    ap.add_argument("--docs", default=str(DOCS))
    ap.add_argument("--out", default=str(DOCS), help="where order1_tokens.csv / .png go")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--stages", action="store_true", help="per stage and checkpoint (needs checkpoints; see above)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="--stages: out_dir of the training runs")
    ap.add_argument("--force", action="store_true", help="--stages: recompute runs that have order1_stages.csv")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--rows", type=int, default=50_000, help="as in paper5_loglinear_probes")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=1e-6)
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    if a.stages:
        if torch is None:
            raise ImportError("--stages needs torch")
        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        index = docs_index(Path(a.docs))
        runs = [Path(p) for p in a.runs] or [Path(a.runs_root) / name for name in index]
        for run in runs:
            if not (run / "checkpoints").is_dir():
                print(f"{run}: no checkpoints, skipped")
                continue
            if (run / "order1_stages.csv").exists() and not a.force:
                print(f"{run}: already done (--force recomputes)")
            else:
                print(f"{run}:", flush=True)
                try:
                    process_stages(run, device, a.rows, a.test_frac, a.ridge)
                except Exception as e:  # keep going over the other runs
                    print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)
                    continue
            dest = index.get(run_name(run) or "")
            if dest is not None:
                shutil.copy2(run / "order1_stages.csv", dest / "order1_stages.csv")
                print(f"{run}: exported -> {dest}", flush=True)
            else:
                print(f"{run}: no docs folder for it; order1_stages.csv stays in the run folder")
        a.plot_only = True  # redraw the figures with the new curves
    csv_path = out_dir / "order1_tokens.csv"
    if not a.plot_only:
        if torch is None:
            raise ImportError("computing needs torch (--plot-only does not)")
        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        runs = [Path(p) for p in a.runs] or sorted(p.parent for p in Path(a.docs).rglob("loglinear_probes.csv"))
        old = list(csv.DictReader(open(csv_path))) if csv_path.exists() else []
        rows = []
        for run in runs:
            run = run.resolve()
            print(f"{run}: ", end="", flush=True)
            try:
                new = process(run, device, a.rows, a.test_frac, a.ridge)
            except Exception as e:  # keep going over the other runs
                print(f"FAILED ({type(e).__name__}: {e})", flush=True)
                continue
            T, V = table(new)
            name = new[0]["run"]
            s0 = step0_from_csv(run)
            print(f"V {V[name]}; ls1 R2 " + ", ".join(f"{f} {T[(name, f, 'ls1')]:.2f}" for f in FEATURES)
                  + (f"; loglinear_probes step 0: {s0:.2f}" if s0 is not None else ""), flush=True)
            rows += new
        done = {r["run"] for r in rows}
        rows = [r for r in old if r["run"] not in done] + rows  # recomputed runs replace their old rows
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    print(f"wrote {csv_path} and {plot(rows, out_dir / 'order1_tokens.png', Path(a.docs))}")
    p2 = plot_order2(rows, out_dir / 'order2_tokens.png', Path(a.docs))
    if p2:
        print(f"wrote {p2}")
    tp = plot_training(rows, out_dir / 'order1_tokens_training.png', Path(a.docs))
    if tp:
        print(f"wrote {tp}")


if __name__ == "__main__":
    main()
