"""How does "was the token before noise?" reach position t? Block 2, opened up and patched. (GPU)

    python scripts/paper5_gprev_route.py                          # every noisy run exported to docs/5-factor
    python scripts/paper5_gprev_route.py runs/paper5_noise/eps0.5
    python scripts/paper5_gprev_route.py RUN --block 3            # another block
    python scripts/paper5_gprev_route.py RUN --plot-only

scripts/paper5_gprev_layers.py found g at position t-1 readable after block 1 and g_prev (the same
number) at position t only after block 2. Attention is the only part of a block that moves anything
between positions, so block 2's attention brings it over, but in one of two ways:
  copy        it reads g where block 1 wrote it at t-1 and writes it into t
  recompute   it brings other things (the tokens, beliefs before them) and the MLP of block 2 at t
              computes g_prev from them
Each held-out row (sequence, position t >= 2) is run as its own sequence, so an edit at t-1 reaches
no other row. Block b (--block, default 2) is opened: the stream before it ("pre", = after block
b-1), its attention output alone at t ("attn"), the stream after the attention ("mid") and after
the whole block ("post"). Affine probes are fitted on training rows, read on held-out ones:

  clean probes   g at t-1 from "pre"; g_prev at t from pre, attn, mid, post. g_prev readable from
                 attn and mid as well as from post -> the attention delivers it (copy, or computed
                 inside the attention's value path); only from post -> the MLP computes it
  attention      mean weight of each head of every block from t to t, t-1, t-2 and earlier
  edits          (each read at t with the clean probes, and in the output at t)
    g_mean       g at t-1 set to its mean along its pattern direction (v = S w, as in
                 scripts/paper5_g_patch.py) in the stream before block b: g removed at t-1
    g_shuffled   g at t-1 set to the exact g of another held-out row: g replaced at t-1
    random       the g_mean edit's size per row along a random unit direction: control
    cut_t-1      block b's attention from t to t-1 removed (all heads, the rest renormalised)
    cut_t-2      the same from t to t-2: control

Read-outs per edit: held-out R² of the clean g_prev probe at attn/mid/post against the exact
g_prev; the transfer slope Δ(g_prev read at t) / Δ(g at t-1 as written), least squares over rows
(for random the Δ of the g_mean edit, so that 0 means "an edit of that size elsewhere does
nothing"); and the output at t split as in scripts/paper5_fisher_split.py (fraction of the first
order and of each pair part taken, KL(bayes || model)). Readings:
  - g_mean drops g_prev at t to R² ~ 0 and the slope is ~1 -> the linear g at t-1 is what is moved
  - g_mean leaves g_prev at t, cut_t-1 removes it -> moved from t-1, but not as the linear g:
    ingredients, or g in other directions
  - cut_t-1 leaves it too -> it comes from other positions as well (recomputed from the tokens)
  - the first-order fraction moves under g_mean / cut_t-1 -> the output at t uses what is moved

Results: <run>/gprev_route.csv (step, member, edit, target, value), gprev_route_meta.json (the block),
gprev_route.png and gprev_route_summary.json, copied to the run's docs folder. Needs torch and the run's checkpoints;
--plot-only and --export-only work from the CSV alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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

try:  # torch only for computing
    import torch
    import torch.nn.functional as F

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_fisher_split import model_rows  # noqa: E402
    from paper5_g_patch import edit_stream, setup  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "edit", "target", "value"]
OUTPUTS = ["gprev_route.csv", "gprev_route_meta.json", "gprev_route.png", "gprev_route_summary.json"]
STAGES = ["pre", "attn", "mid", "post"]
EDITS = ["none", "g_mean", "g_shuffled", "random", "cut_t-1", "cut_t-2"]
SLOPE_EDITS = ["g_mean", "g_shuffled", "random"]
KEYS = ["t", "t-1", "t-2", "earlier"]  # attention from t to these keys
COLORS = {"none": "k", "g_mean": "#d62728", "g_shuffled": "#ff7f0e", "random": "#7f7f7f",
          "cut_t-1": "#1f77b4", "cut_t-2": "#9edae5"}
LABELS = {"none": "unpatched", "g_mean": "g at t-1 removed (mean)", "g_shuffled": "g at t-1 of another row",
          "random": "random edit, size of the removal", "cut_t-1": "attention t -> t-1 cut",
          "cut_t-2": "attention t -> t-2 cut (control)"}


# ---------------------------------------------------------------------------
# The model, opened up at one block (torch)
# ---------------------------------------------------------------------------

def attention(model, blk, h, cut=None):
    """bsg.model's attention with explicit weights. h (E, B, L, D); cut (B, L, L) bool removes
    (query, key) edges in every head, renormalising the rest. Returns output and weights (E, B, H, L, L)."""
    E, B, L, _ = h.shape
    H, dh = model.cfg.n_heads, model.d_head
    q, k, v = (model._lin(h, W, b).view(E, B, L, H, dh).transpose(2, 3)
               for W, b in ((blk.W_Q, blk.b_Q), (blk.W_K, blk.b_K), (blk.W_V, blk.b_V)))
    if model.cfg.pos == "rotary":
        q, k = (model._rotary(x.reshape(E * B, H, L, dh)).view(E, B, H, L, dh) for x in (q, k))
    s = q @ k.transpose(-1, -2) / math.sqrt(dh)
    causal = torch.ones(L, L, dtype=torch.bool, device=h.device).tril()
    w = torch.softmax(s.masked_fill(~causal, float("-inf")), -1)
    if cut is not None:
        w = w.masked_fill(cut[None, :, None], 0.0)
        w = w / w.sum(-1, keepdim=True)
    z = (w @ v).transpose(2, 3).reshape(E, B, L, H * dh)
    return model._lin(z, blk.W_O, blk.b_O), w


def forward(model, inp, block: int, edit=None, cut=None):
    """bsg.model's forward with block `block` (1-based) opened: edit(h) -> h is applied to the stream
    before it, cut (B, L, L) to its attention. Returns logits and {pre, attn, mid, post} (E, B, L, D),
    and the attention weights of every block."""
    E, B, L = inp.shape
    idx = torch.arange(E, device=inp.device).view(E, 1, 1)
    h = model.W_E[idx, inp]
    if model.cfg.pos == "learned":
        h = h + model.W_pos[:, None, :L, :]
    st, weights = {}, []
    for i, blk in enumerate(model.blocks, 1):
        if i == block:
            if edit is not None:
                h = edit(h)
            st["pre"] = h
        a, w = attention(model, blk, model._norm(h, getattr(blk, "ln1_w", None), getattr(blk, "ln1_b", None)),
                         cut if i == block else None)
        weights.append(w)
        h = h + a
        if i == block:
            st["attn"], st["mid"] = a, h
        if not model.cfg.attn_only:
            h = h + model._mlp(blk, model._norm(h, getattr(blk, "ln2_w", None), getattr(blk, "ln2_b", None)))
        if i == block:
            st["post"] = h
    hf = model._norm(h, getattr(model, "lnf_w", None), getattr(model, "lnf_b", None))
    return model._lin(hf, model.W_U, model.b_U), st, weights


@torch.no_grad() if torch is not None else (lambda f: f)
def run_rows(model, ev, rows, block: int, probe=None, y=None, u=None, cut_back: int | None = None,
             logp: bool = True, chunk: int = 1024) -> dict:
    """Every row (flat index seq * L + t) run as its own sequence. At the rows: 'prev' (the stream
    before block b at t-1), the STAGES at t (E, R, D), 'logp' (E, R, V), 'attn_w' (E, R, n_blocks, H,
    L): weights from t. probe = (W, C, V) and y (R,): edit the stream before block b at t-1 so that
    the probe reads y (along the unit direction u with the same size, if given). cut_back = k: cut
    block b's attention from t to t-k."""
    n, L = ev.inputs.shape
    E = model.E
    out = {}
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        seq, t = r // L, r % L
        B, ar = len(r), torch.arange(len(r), device=r.device)
        inp = ev.inputs[seq].unsqueeze(0).expand(E, -1, -1)
        edit = cut = None
        if probe is not None:
            Yg = torch.zeros(B, L, dtype=torch.float64, device=r.device)
            mask = torch.zeros_like(Yg)
            Yg[ar, t - 1] = y[a:a + chunk]
            mask[ar, t - 1] = 1.0
            W, C, V_ = probe
            edit = lambda h: edit_stream(h.double(), W, C, V_, Yg, mask, u).to(h.dtype)
        if cut_back is not None:
            cut = torch.zeros(B, L, L, dtype=torch.bool, device=r.device)
            cut[ar, t, t - cut_back] = True
        logits, st, weights = forward(model, inp, block, edit, cut)
        got = {"prev": st["pre"][:, ar, t - 1]}
        got.update({s: st[s][:, ar, t] for s in STAGES})
        got["attn_w"] = torch.stack([w.permute(1, 3, 0, 2, 4)[ar, t].transpose(0, 1) for w in weights], 2)  # (E, B, n_blocks, H, L)
        if logp:
            got["logp"] = torch.log_softmax(logits[:, ar, t].double(), -1)
        for k, v in got.items():
            out.setdefault(k, []).append(v.double())
    return {k: torch.cat(v, 1) for k, v in out.items()}


def key_weights(attn_w, rows, L: int) -> dict[str, torch.Tensor]:
    """Mean attention weight from t to t, t-1, t-2 and earlier keys: {key: (E, n_blocks, H)}."""
    t = rows % L
    pos = torch.arange(L, device=rows.device)
    back = t[:, None] - pos[None]  # (R, L): how far back each key is
    sel = {"t": back == 0, "t-1": back == 1, "t-2": back == 2, "earlier": back >= 3}
    return {k: (attn_w * m[None, :, None, None, :]).sum(-1).mean(1) for k, m in sel.items()}


def slope(d_read, d_g):
    return float((d_read * d_g).sum() / (d_g * d_g).sum().clamp_min(1e-30))


def process_run(run: Path, device, block: int, n_rows: int, test_frac: float, ridge: float,
                max_ck: int, quiet: bool) -> Path:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    S = setup(cfg, device, ["g_prev"], n_rows, test_frac)
    ex, L, fit, ev = S["ex"], S["L"], S["fit"], S["ev"]
    n_layers = int(cfg["model"]["n_layers"])
    if not 1 <= block <= n_layers:
        raise ValueError(f"--block {block}: the model has blocks 1..{n_layers}")
    tr, te = S["tr_rows"], S["te_rows"]
    y_tr, y_te = S["y_tr"]["g_prev"][:, 0], S["y_te"]["g_prev"][:, 0]  # g_prev at t = g at t-1
    if not quiet:
        print(f"{run}: block {block}; {len(tr)} probe rows, {len(te)} held-out rows; checks "
              + ", ".join(f"{k} {v:.1e}" for k, v in S["checks"].items()), flush=True)
    cks = sorted((run / "checkpoints").glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    if max_ck and len(cks) > max_ck:  # spread evenly in log step, always with the last
        idx = np.unique(np.round(np.geomspace(1, len(cks), max_ck)).astype(int) - 1)
        cks = [cks[i] for i in idx]
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), ex.V + int(cfg["data"]["bos"]), ex.V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    E, D = model.E, int(cfg["model"]["d_model"])
    gen = torch.Generator().manual_seed(cfg["seed"] + 11)
    U = torch.randn(E, D, generator=gen, dtype=torch.float64)
    U = (U / U.norm(dim=1, keepdim=True)).to(device)
    perm = torch.as_tensor(np.random.default_rng(cfg["seed"] + 13).permutation(len(te)), device=device)
    out = []

    def add(step, e, edit, target, value):
        out.append(dict(step=step, member=e, edit=edit, target=target, value=float(value)))

    for n_ck, ck in enumerate(cks):
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        A_tr = run_rows(model, ev, tr, block, logp=False)
        A_te = run_rows(model, ev, te, block)
        if n_ck == 0:  # the opened forward is bsg.model's
            seq, t = te[:256] // L, te[:256] % L
            ref = model(ev.inputs[seq].unsqueeze(0).expand(E, -1, -1))[:, torch.arange(len(seq)), t]
            err = float((torch.log_softmax(ref.double(), -1) - A_te["logp"][:, :256]).abs().max())
            if err > 1e-4:
                raise RuntimeError(f"the opened forward differs from bsg.model ({err:.1e})")
        # probes, per member: g at t-1 (and its pattern direction), g_prev at t per stage
        W, C, Sw, P = [], [], [], {s: [] for s in STAGES}
        for e in range(E):
            X = A_tr["prev"][e]
            w_, c_ = _fit_affine(X, y_tr.unsqueeze(1), ridge)
            W.append(w_[:, 0])
            C.append(c_[0])
            Xc = X - X.mean(0)
            Sw.append(Xc.T @ (Xc @ w_[:, 0]) / len(Xc))
            add(step, e, "none", "r2:g@t-1", _r2(y_te.unsqueeze(1), A_te["prev"][e] @ w_ + c_))
            for s in STAGES:
                P[s].append(_fit_affine(A_tr[s][e], y_tr.unsqueeze(1), ridge))
        W, C, Sw = torch.stack(W), torch.stack(C), torch.stack(Sw)
        g_read = (A_te["prev"] * W[:, None]).sum(-1) + C[:, None]  # (E, R), clean, at t-1
        read = lambda A, s, e: (A[s][e] @ P[s][e][0] + P[s][e][1])[:, 0]
        clean = {s: torch.stack([read(A_te, s, e) for e in range(E)]) for s in STAGES}
        kw = key_weights(A_te["attn_w"], te, L)
        for e in range(E):
            for k, v in kw.items():
                for b_ in range(v.shape[1]):
                    for h_ in range(v.shape[2]):
                        add(step, e, "none", f"attn:b{b_ + 1}:h{h_ + 1}:{k}", v[e, b_, h_])
        mean_y = torch.full_like(y_te, float(y_tr.mean()))
        runs = {"none": A_te,
                "g_mean": run_rows(model, ev, te, block, (W, C, Sw), mean_y),
                "g_shuffled": run_rows(model, ev, te, block, (W, C, Sw), y_te[perm]),
                "random": run_rows(model, ev, te, block, (W, C, Sw), mean_y, u=U),
                "cut_t-1": run_rows(model, ev, te, block, cut_back=1),
                "cut_t-2": run_rows(model, ev, te, block, cut_back=2)}
        if n_ck == 0:  # the edits do what they say
            got = (runs["g_shuffled"]["prev"] * W[:, None]).sum(-1) + C[:, None]
            err = float((got - y_te[perm][None]).abs().max())
            w_cut = runs["cut_t-1"]["attn_w"][:, :, block - 1]  # (E, R, H, L)
            t_ = te % L
            w_gone = float(w_cut[:, torch.arange(len(te)), :, t_ - 1].abs().max())
            w_sum = float((w_cut.sum(-1) - 1).abs().max())
            if err > 1e-6 or w_gone > 0 or w_sum > 1e-5:
                raise RuntimeError(f"edit check failed: probe after edit off by {err:.1e}, "
                                   f"cut weight {w_gone:.1e}, weights sum to 1 +- {w_sum:.1e}")
        d_g = {"g_mean": mean_y[None] - g_read, "g_shuffled": y_te[perm][None] - g_read}
        d_g["random"] = d_g["g_mean"]
        for edit, A in runs.items():
            for e in range(E):
                for s in STAGES:
                    if s == "pre" and edit != "none":
                        continue  # the stream at t before block b is not touched by any edit
                    r_ = read(A, s, e)
                    add(step, e, edit, f"r2:{s}", _r2(y_te.unsqueeze(1), r_.unsqueeze(1)))
                    if edit in SLOPE_EDITS and s != "pre":
                        add(step, e, edit, f"slope:{s}", slope(r_ - clean[s][e], d_g[edit][e]))
                for row in model_rows(fit, S["bayes_dir"], S["f"], S["b"], A["logp"][e].cpu().numpy(), step, e):
                    add(step, e, edit, row["target"], row["value"])
        if not quiet:
            m = lambda edit, t: np.mean([r["value"] for r in out if r["step"] == step and r["edit"] == edit
                                         and r["target"] == t])
            print(f"  step {step:>8,}  g@t-1 {m('none', 'r2:g@t-1'):.2f}  g_prev@t pre/attn/mid/post "
                  + "/".join(f"{m('none', f'r2:{s}'):.2f}" for s in STAGES)
                  + f"  attn t->t-1 (heads) " + " ".join(f"{float(kw['t-1'][:, block - 1, h].mean()):.2f}"
                                                         for h in range(kw['t-1'].shape[2]))
                  + "  post R2 under " + " ".join(f"{k} {m(k, 'r2:post'):.2f}" for k in EDITS[1:])
                  + f"  slope post (mean) {m('g_mean', 'slope:post'):.2f}", flush=True)
    with open(run / "gprev_route.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    with open(run / "gprev_route_meta.json", "w", encoding="utf-8") as fh:
        json.dump({"block": block}, fh)
    return run / "gprev_route.csv"


# ---------------------------------------------------------------------------
# Summary, plot, export (no torch)
# ---------------------------------------------------------------------------

def load(run: Path):
    return list(csv.DictReader(open(run / "gprev_route.csv", encoding="utf-8")))


def table(rows) -> dict:
    """{(edit, target): {step: mean over members}}"""
    d = {}
    for r in rows:
        d.setdefault((r["edit"], r["target"]), {}).setdefault(int(r["step"]), []).append(float(r["value"]))
    return {k: {s: float(np.mean(v)) for s, v in sorted(by.items())} for k, by in d.items()}


def curve(T, edit, target):
    by = T.get((edit, target), {})
    s = np.array(sorted(by))
    return np.maximum(s, 1), np.array([by[k] for k in sorted(by)])


def block_of(run: Path) -> int:
    p = run / "gprev_route_meta.json"
    return int(json.load(open(p))["block"]) if p.exists() else 2


def heads(T, block: int) -> list[int]:
    return sorted({int(t.split(":")[2][1:]) for (e, t) in T if t.startswith(f"attn:b{block}:")})


def summary(run: Path) -> dict:
    T = table(load(run))
    b = block_of(run)
    last = max(max(v) for v in T.values())
    at = lambda e, t: T.get((e, t), {}).get(last)
    first = {}
    for s in STAGES:
        x, y = curve(T, "none", f"r2:{s}")
        above = np.nonzero(y > 0.5)[0]
        first[s] = int(x[above[0]]) if len(above) else None
    frac = sorted({t for (e, t) in T if t.startswith("frac:")})
    out = {
        "block": b, "last checkpoint": last,
        "g_prev at t, first step with R2 > 0.5 (unpatched, mean over members)": first,
        "last checkpoint, unpatched": {"R2 g at t-1 (before block)": at("none", "r2:g@t-1"),
                                       **{f"R2 g_prev at t, {s}": at("none", f"r2:{s}") for s in STAGES}},
        "last checkpoint, attention weight t -> key, per head": {
            f"block {bb}": {k: [at("none", f"attn:b{bb}:h{h}:{k}") for h in heads(T, bb)] for k in KEYS}
            for bb in sorted({int(t.split(':')[1][1:]) for (e, t) in T if t.startswith("attn:")})},
        "last checkpoint, per edit": {
            e: {**{f"R2 g_prev at t, {s}": at(e, f"r2:{s}") for s in STAGES[1:]},
                **({f"slope {s}": at(e, f"slope:{s}") for s in STAGES[1:]} if e in SLOPE_EDITS else {}),
                **{f"change in {t}": (at(e, t) - at("none", t)) if at(e, t) is not None else None for t in frac},
                "KL ratio patched / unpatched": at(e, "kl_model") / at("none", "kl_model")}
            for e in EDITS[1:]},
    }
    with open(run / "gprev_route_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return out


def plot(run: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = table(load(run))
    b = block_of(run)
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.4))
    ax = ax.ravel()
    stage_lab = {"pre": f"before block {b}", "attn": f"block {b} attention output alone",
                 "mid": f"after block {b}'s attention", "post": f"after block {b} (with its MLP)"}
    cm = plt.get_cmap("viridis")
    a = ax[0]
    for i, s in enumerate(STAGES):
        a.plot(*curve(T, "none", f"r2:{s}"), color=cm(i / 3), lw=1.8, label=f"g_prev at t, {stage_lab[s]}")
    a.plot(*curve(T, "none", "r2:g@t-1"), color="k", ls="--", lw=1.4, label=f"g at t-1, before block {b}")
    a.set_ylim(-0.05, 1.02)
    a.set_ylabel("held-out R² (affine probe)")
    a.set_title(f"Where in block {b} g_prev appears at t", fontsize=9)
    a = ax[1]
    hc = plt.get_cmap("tab10")
    for h in heads(T, b):
        for k, ls in (("t-1", "-"), ("t-2", "--"), ("t", ":")):
            a.plot(*curve(T, "none", f"attn:b{b}:h{h}:{k}"), color=hc(h - 1), ls=ls, lw=1.6,
                   label=f"head {h}, to {k}")
    a.set_ylim(-0.02, 1.02)
    a.set_ylabel("mean attention weight from t")
    a.set_title(f"Block {b}'s attention from t", fontsize=9)
    panels = [("r2:post", f"g_prev at t after block {b}, clean probe, under each edit", "held-out R²"),
              ("slope:post", f"transfer: Δ g_prev read at t / Δ g written at t-1\n(solid after block {b}, "
                             f"dashed after its attention)", "slope"),
              ("frac:first order", "output at t: change in the first-order fraction", "patched - unpatched"),
              ("kl_model", "output at t: KL(bayes ‖ model) patched / unpatched", "ratio")]
    for a, (t, title, yl) in zip(ax[2:], panels):
        for e in EDITS:
            if t.startswith("slope") and e not in SLOPE_EDITS:
                continue
            if e == "none" and t != "r2:post":
                continue
            x, y = curve(T, e, t)
            if not len(x):
                continue
            if t == "frac:first order":
                y = y - curve(T, "none", t)[1]
            elif t == "kl_model":
                y = y / curve(T, "none", t)[1]
            a.plot(x, y, color=COLORS[e], lw=1.8, label=LABELS[e])
            if t.startswith("slope"):
                a.plot(*curve(T, e, "slope:mid"), color=COLORS[e], ls="--", lw=1.2)
        a.set_title(title, fontsize=9)
        a.set_ylabel(yl)
        a.axhline({"kl_model": 1}.get(t, 0), color="grey", lw=0.8)
        if t == "slope:post":
            a.axhline(1, color="grey", lw=0.5, ls=":")
    ax[2].set_ylim(-1.0, 1.02)  # the cut and the swap push the clean probe below 0
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7, loc="upper left")
    ax[1].legend(fontsize=6.5, loc="upper left", ncol=2)
    ax[2].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"{run_label(run)}\nhow g_prev (= g at t-1) reaches position t through block {b}", fontsize=10)
    fig.tight_layout()
    path = run / "gprev_route.png"
    fig.savefig(path, dpi=110)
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
    ap.add_argument("--block", type=int, default=2, help="the block to open (1-based)")
    ap.add_argument("--checkpoints", type=int, default=0,
                    help="at most this many checkpoints, spread in log step (default: all)")
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw from gprev_route.csv")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--rows", type=int, default=20_000, help="probe rows (held-out rows: see paper5_g_patch.setup)")
    ap.add_argument("--test-frac", type=float, default=0.2, help="share of sequences held out")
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
                if (run / "gprev_route.csv").exists() and not a.force:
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
                    process_run(run, device, a.block, a.rows, a.test_frac, a.ridge, a.checkpoints, a.quiet)
            if (run / "gprev_route.csv").exists():
                if not a.export_only:
                    s = summary(run)
                    print(f"{run}: wrote {plot(run)}; last checkpoint, unpatched: "
                          + json.dumps(s["last checkpoint, unpatched"]), flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
