"""Does the model route other factors' evidence through g? Counterfactual tokens with g clamped. (GPU)

    python scripts/paper5_g_mediation.py                       # every noisy run exported to docs/5-factor
    python scripts/paper5_g_mediation.py runs/paper5_noise/eps0.5
    python scripts/paper5_g_mediation.py RUN --plot-only
    python scripts/paper5_g_mediation.py --table               # cross-run table g_mediation_runs.csv and
                                                               # g_mediation_revision.png in docs/5-factor

The pooling hypothesis (docs/5-factor/README.md, section 6): the more factors, the more the model
lets one factor's prediction depend on the others' parts of the token through a single scalar, g
(P(last token genuine)), instead of through direct paths. Test, at every weight checkpoint:

  1. Take a held-out row (sequence, position p with t >= 2 tokens seen) and change only factor j's
     part of the last token x_t (to another value, uniformly). The model's prediction of factor i's
     next sub-token (its marginal over the next token, i != j) moves by Delta_total: the total effect
     of x_t,j on factor i.
  2. Run the counterfactual again, but at residual stage l edit the stream at p so that the g probe
     reads what it read on the original token (the edit of scripts/paper5_g_patch.py, along the
     pattern direction S w: g clamped). The prediction moves by Delta_direct.
  3. Mediated share = 1 - <Delta_direct, Delta_total> / <Delta_total, Delta_total>: how much of the
     effect goes away when g cannot change. Inner products in the Fisher metric of factor i's
     original marginal (centred log-probabilities), summed over rows, per member.
     Control: an edit of the same size per row along a random unit direction ("random").

The exact filter gives the reference. There, x_t,j reaches factor i only through whether tokens were
noise: through g (the mixture of the genuine and noise readings of x_t) and through the revision of
x_(t-1) (the corrected marginals). Holding g fixed in the exact update, g Ahat(x') + (1 - g) Nhat,
leaves the revision; 1 minus what is left is the exact share through g ("exact"). Also: the exact
total effect's size and its alignment (cosine, in the exact metric) with the model's.

Which routes, against the exact filter (same rows, the exact filter's metric). In the exact filter
the effect splits into the g route and the revision route (Delta_rev = the effect with g held: the
corrected marginals). For the model, at each stage:
  cosine        of the model's total effect with the exact one
  g route       <Delta_total - Delta_direct, Delta_g,exact> / |Delta_g,exact|^2: how much of the exact
                g route the model's g part carries (1 = all of it)
  revision      <Delta_direct, Delta_rev> / |Delta_rev|^2: how much of the exact revision route the
                model's part outside g carries
  rest          |Delta_direct|^2 minus its part along Delta_rev, in units of |Delta_total,exact|^2:
                what the model's part outside g does that the exact revision route does not
  g outside     <Delta_direct, Delta_g,exact> / |Delta_g,exact|^2: the exact g route carried outside
                the clamp (g route total = g route + g outside)
  revision in g <Delta_total - Delta_direct, Delta_rev> / |Delta_rev|^2
  neither       |Delta_total|^2 (1 - cosine^2) / |Delta_total,exact|^2: the model's effect along
                neither exact route (the cross-factor part of the fitting error)
The four cross terms add up to <Delta_total, Delta_total,exact> ("check" = 0).

Clamps (layer column): each stage alone with g ("0" = embeddings, "1" ... = after block i); g at
every block at once, in sequence, so a later block cannot recompute it along its own g direction
("all"); g, logit g and g(1 - g) held together after block 1 ("1+nl") and at every block
("all+nl"), so g carried as one of these nonlinear forms is blocked too. If the g route outside the
clamp is g in other places or forms, "g route" grows from "1" to "all" to "all+nl".
If the part outside g is the corrected marginals, "revision" rises with the first-order fraction
(fisher_split) and "rest" stays small.

Prediction of the hypothesis: the model's mediated share grows with the number of factors (2B low,
1M+2B and 3M higher, 3M+2B and 5M highest), at comparable alignment with the exact effect. A null result is weak
(g may be used nonlinearly or in other directions: that counts as "direct" here).

Results: <run>/g_mediation.csv (step, member, layer, direction, i, j, metric, value; exact rows have
step -1, member -1), g_mediation.png and g_mediation_summary.json, copied to the run's docs folder;
--table: one line per exported run in <docs>/g_mediation_runs.csv.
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

from paper5_g_patch import MIN_PROBE_R2  # noqa: E402
from bsg.labels import run_label, run_labels  # noqa: E402
from paper5_loglinear_probes import docs_index, run_name  # noqa: E402
from paper5_noise_surprise import MIN_T  # noqa: E402

try:  # torch only for computing
    import torch

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
    from paper5_g_patch import setup  # noqa: E402
    from paper5_loglinear_probes import activations  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

FIELDS = ["step", "member", "layer", "direction", "i", "j", "metric", "value"]
DIRECTIONS = ["pattern", "probe"]
OUTPUTS = ["g_mediation.csv", "g_mediation.png", "g_mediation_summary.json"]
TYPE = {True: "Mess3", False: "Bloch"}  # Exact.hmm -> name
FEATURES = ["g", "logit_g", "gw"]  # probed forms of g (gw = g(1 - g)); the "+nl" clamps hold all three
EXTRA = ["all", "1+nl", "all+nl"]  # clamps beyond one stage with g alone


def clamp_configs(layers: list[str]) -> dict[str, tuple[list[str], int]]:
    """label -> (stages clamped, number of FEATURES held): each stage alone with g (labels "0", "1",
    ...), g at every block ("all", sequentially, so later blocks cannot recompute it along their
    own g direction), g, logit g and g(1 - g) after block 1 ("1+nl") and at every block ("all+nl").
    The embeddings (stage 0) are left out of the multi-stage clamps: g is not readable there."""
    blocks = [l for l in layers if l != "0"]
    out = {l: ([l], 1) for l in layers}
    out.update({"all": (blocks, 1), "1+nl": (["1"], len(FEATURES)), "all+nl": (blocks, len(FEATURES))})
    return out


# ---------------------------------------------------------------------------
# Pieces that need no torch
# ---------------------------------------------------------------------------

def clamp_edit(h, W, C, V, Y, mask, u=None):
    """Edit the stream h (E, B, L, D) where mask (B, L) is set so that k affine probes h.W_f + C_f
    read Y (E, B, L, k), moving within the span of the directions V (E, k, D): h + a V with
    (W V^T) a = Y - (h W^T + C), per member and row (least squares if W V^T is near singular). With k = 1 this is paper5_g_patch.edit_stream.
    With a unit direction u (E, D), an edit of the same size per row goes along u instead (control).
    numpy or torch."""
    xp = torch if (torch is not None and torch.is_tensor(h)) else np
    # pseudo-inverse: the probed forms of g can have nearly parallel directions; then the edit is the
    # least-squares one instead of a huge one
    inv = (lambda G: torch.linalg.pinv(G, rtol=1e-6)) if xp is torch else (lambda G: np.linalg.pinv(G, rcond=1e-6))
    yhat = xp.einsum("ebld,ekd->eblk", h, W) + C[:, None, None, :]
    G = xp.einsum("ekd,ejd->ekj", W, V)
    a = xp.einsum("ekj,eblj->eblk", inv(G), Y - yhat) * mask[None, :, :, None]
    delta = xp.einsum("eblk,ekd->ebld", a, V)
    if u is not None:
        size = (delta * delta).sum(-1) ** 0.5
        delta = size[..., None] * u[:, None, None, :]
    return h + delta


def strides(vocab: list[int]) -> list[int]:
    """Token x = sum_i z_i * stride_i with z_i = factor i's part (Exact.split: factor 0 fastest)."""
    out, s = [], 1
    for v in vocab:
        out.append(s)
        s *= v
    return out


def swap_part(x: np.ndarray, j: int, vocab: list[int], rng) -> np.ndarray:
    """x with factor j's part replaced by another value, uniformly among the other v_j - 1."""
    st = strides(vocab)[j]
    z = (x // st) % vocab[j]
    new = (z + 1 + rng.integers(0, vocab[j] - 1, size=len(x))) % vocab[j]
    return x + (new - z) * st


def factor_marginal(P: np.ndarray, vocab: list[int], i: int) -> np.ndarray:
    """Factor i's marginal (..., v_i) of next-token probabilities P (..., V)."""
    K = len(vocab)
    Q = P.reshape(*P.shape[:-1], *reversed(vocab))  # C order: the last axis is factor 0
    lead = P.ndim - 1
    keep = lead + (K - 1 - i)
    return Q.sum(tuple(a for a in range(lead, lead + K) if a != keep))


def fisher(q: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """<u, v> = sum_z q (u - E_q u)(v - E_q v) over the last axis."""
    uc = u - (q * u).sum(-1, keepdims=True)
    vc = v - (q * v).sum(-1, keepdims=True)
    return (q * uc * vc).sum(-1)


def log_marginals(P: np.ndarray, vocab: list[int]) -> list[np.ndarray]:
    return [np.log(np.maximum(factor_marginal(P, vocab, i), 1e-300)) for i in range(len(vocab))]


def exact_effects(ex, eta1: np.ndarray, x: np.ndarray, x_cf: np.ndarray) -> dict:
    """Exact filter: factor marginals of the next-token prediction after x and after x_cf, and after
    x_cf with g held at its value for x. Returns {"orig", "total", "fixed"}: lists over factors of log
    marginals (R, v_i)."""
    g0, _, _ = ex.genuine(eta1, x)
    _, A_cf, N_cf = ex.genuine(eta1, x_cf)
    fixed = g0[:, None] * A_cf + (1 - g0[:, None]) * N_cf

    def lm(eta):
        P = ex.predict(ex.table(eta))
        return log_marginals(P / P.sum(1, keepdims=True), ex.vocab)
    return {"orig": lm(ex.step(eta1, x)), "total": lm(ex.step(eta1, x_cf)), "fixed": lm(fixed)}


def shares(rows: list[dict], weights: dict | None = None) -> dict:
    """Mediated shares from the summed inner products, keyed (step, layer, direction, i, j); also
    'random' and 'exact'. rows: CSV rows with float values."""
    acc = {}
    for r in rows:
        k = (int(r["step"]), r["layer"], r["direction"], int(r["i"]), int(r["j"]))
        acc.setdefault(k, {}).setdefault(r["metric"], []).append(float(r["value"]))
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()}


def mediated(d: dict, kind: str = "med") -> float:
    """1 - <direct, total> / <total, total> from a dict of mean inner products."""
    te = d.get("te", np.nan)
    return float(1 - d.get(kind, np.nan) / te) if te and te > 0 else float("nan")


def routes(M: dict, step: int, layer: str, direction: str, pairs=None) -> dict:
    """The model's effect against the exact filter's routes, pooled over pairs (i, j): share through g,
    sizes in units of the exact total effect, cosine with the exact effect, and the regression
    coefficients on the exact g route and revision route (see the module doc). NaN where the
    inner products are missing (older CSVs)."""
    tot = {}
    for (s_, l, dr, i, j), d in M.items():
        if pairs is not None and (i, j) not in pairs:
            continue
        if s_ == step and l == layer and dr == direction:
            for m, v in d.items():
                tot[m] = tot.get(m, 0.0) + v
        elif s_ == -1:
            for m, v in d.items():
                tot["ex_" + m] = tot.get("ex_" + m, 0.0) + v
    g = lambda k: tot.get(k, float("nan"))  # noqa: E731
    te_ex, rr = g("ex_te"), g("ex_rr")
    gg = te_ex - 2 * g("ex_med") + rr  # |Delta_exact - Delta_rev|^2: the exact g route
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = g("x_tot") / np.sqrt(g("m_tt") * te_ex)
        return {"share_g": 1 - g("med") / g("te"), "size": g("m_tt") / te_ex, "cosine": cos,
                "g_route": g("x_g") / gg, "revision": g("x_rev") / rr,
                "g_outside": g("x_dg") / gg, "g_route_total": (g("x_g") + g("x_dg")) / gg,
                "revision_in_g": g("x_grev") / rr,
                "outside_g": g("d_dd") / te_ex, "rest": (g("d_dd") - g("x_rev") ** 2 / rr) / te_ex,
                "neither": g("m_tt") / te_ex * (1 - cos ** 2), "exact_revision": rr / te_ex,
                "exact_g": gg / te_ex,
                # the four cross terms add up to <total, exact total>: 0 up to rounding
                "check": (g("x_g") + g("x_dg") + g("x_grev") + g("x_rev") - g("x_tot")) / te_ex}


def pooled_share(M: dict, step: int, layer: str, direction: str, kind: str = "med", pairs=None) -> float:
    """Mediated share over pairs (i, j), weighted by the total effect's size: 1 - sum num / sum te."""
    num = den = 0.0
    for (s, l, dr, i, j), d in M.items():
        if s == step and l == layer and dr == direction and (pairs is None or (i, j) in pairs) and kind in d:
            num += d[kind]
            den += d["te"]
    return float(1 - num / den) if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# One run (torch)
# ---------------------------------------------------------------------------

def process_run(run: Path, device, directions, n_rows: int, n_med: int, test_frac: float, ridge: float,
                quiet: bool, chunk: int = 1024) -> Path:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    S = setup(cfg, device, ["g", "logit_g"], n_rows, test_frac)
    ev, ex, L, s0 = S["ev"], S["ex"], S["L"], S["s0"]
    K, vocab, V = ex.K, ex.vocab, ex.V
    rng = np.random.default_rng(cfg["seed"] + 29)
    pick = rng.permutation(len(S["s_te"]))[:n_med]
    seq = S["s_te"][pick] + s0  # rows: (sequence, position) of held-out sequences, t >= MIN_T
    pos = S["p_te"][pick]
    X0 = ev.inputs[torch.as_tensor(seq, device=ev.inputs.device)].clone()  # (R, L)
    x = X0[torch.arange(len(seq), device=X0.device), torch.as_tensor(pos, device=X0.device)].cpu().numpy()
    if (x >= V).any() or (pos < MIN_T).any():
        raise RuntimeError("a mediation row does not end on a process token")
    x_cf = {j: swap_part(x, j, vocab, rng) for j in range(K)}
    eta1 = ev.beliefs[torch.as_tensor(seq, device=ev.beliefs.device),
                      torch.as_tensor(pos - 1, device=ev.beliefs.device)].double().cpu().numpy()
    out = []
    # exact reference (no model): per pair, mean inner products in the exact metric
    exact = {j: exact_effects(ex, eta1, x, x_cf[j]) for j in range(K)}
    for j in range(K):
        for i in range(K):
            if i == j:
                continue
            q = np.exp(exact[j]["orig"][i])
            dt = exact[j]["total"][i] - exact[j]["orig"][i]
            df = exact[j]["fixed"][i] - exact[j]["orig"][i]
            for m, v in [("te", fisher(q, dt, dt)), ("med", fisher(q, df, dt)), ("rr", fisher(q, df, df))]:
                out.append(dict(step=-1, member=-1, layer="-", direction="exact", i=i, j=j, metric=m,
                                value=float(v.mean())))

    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), V + int(cfg["data"]["bos"]), V,
                                int(cfg["data"]["ctx_len"]), int(cfg["train"]["n_seeds"]),
                                seed=cfg["seed"]).to(device).eval()
    E = model.E
    layers = [str(i) for i in range(int(cfg["model"]["n_layers"]) + 1)]
    clamps = clamp_configs(layers)  # label -> (stages, number of features)
    gen = torch.Generator().manual_seed(cfg["seed"] + 31)
    U = torch.randn(E, int(cfg["model"]["d_model"]), generator=gen, dtype=torch.float64)
    U = (U / U.norm(dim=1, keepdim=True)).to(device)
    R = len(seq)

    @torch.no_grad()
    def read(inp, pc, edit=None, resid=False):
        """log p (E, r, V) at each row's position pc (float64, cpu) and, if asked, the residual stream."""
        res = model(inp.unsqueeze(0).expand(E, -1, -1).to(device), return_resid=resid, edit=edit)
        logits, rs = res if resid else (res, None)
        ar = torch.arange(inp.shape[0], device=logits.device)
        lp = torch.log_softmax(logits[:, ar, pc.to(logits.device)].double(), -1)
        return lp.cpu().numpy(), rs

    for ck in cks:
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        acts_tr = activations(model, ev, S["tr_rows"], layers)[0]
        acts_te = activations(model, ev, S["te_rows"], layers)[0]
        g_tr, g_te = S["y_tr"]["g"], S["y_te"]["g"]
        feats_tr = [g_tr, S["y_tr"]["logit_g"], g_tr * (1 - g_tr)]  # FEATURES, g first
        feats_te = [g_te, S["y_te"]["logit_g"], g_te * (1 - g_te)]
        probes = {}
        for l in layers:
            W = torch.zeros(E, len(FEATURES), acts_tr[l].shape[-1], dtype=torch.float64, device=device)
            C = torch.zeros(E, len(FEATURES), dtype=torch.float64, device=device)
            Sw = torch.zeros_like(W)
            for e in range(E):
                Xc = acts_tr[l][e] - acts_tr[l][e].mean(0)
                for f, (y_tr, y_te) in enumerate(zip(feats_tr, feats_te)):
                    w_, c_ = _fit_affine(acts_tr[l][e], y_tr, ridge)
                    W[e, f], C[e, f] = w_[:, 0], c_[0]
                    Sw[e, f] = Xc.T @ (Xc @ w_[:, 0]) / len(Xc)
                    out.append(dict(step=step, member=e, layer=l, direction="-", i=-1, j=-1,
                                    metric="probe_r2" if f == 0 else f"probe_r2:{FEATURES[f]}",
                                    value=_r2(y_te, acts_te[l][e] @ w_ + c_)))
            probes[l] = (W, C, Sw)
        sums = {}  # (layer, direction, i, j, metric) -> (E,) summed over rows

        def add(key, val):
            sums[key] = sums.get(key, 0.0) + val.sum(1)

        for a in range(0, R, chunk):
            b = min(R, a + chunk)
            ar = torch.arange(b - a, device=device)
            pc = torch.as_tensor(pos[a:b], device=device)
            lp0, rs0 = read(X0[a:b], pc, resid=True)
            lm0 = log_marginals(np.exp(lp0), vocab)
            mask = torch.zeros(b - a, L, dtype=torch.float64, device=device)
            mask[ar, pc] = 1.0
            y0 = {}  # the probes' readings on the original token, at each row's position
            for l in layers:
                W, C, _ = probes[l]
                h = rs0[int(l)][:, ar, pc].double()  # (E, r, D)
                Y = torch.zeros(E, b - a, L, len(FEATURES), dtype=torch.float64, device=device)
                Y[:, ar, pc] = torch.einsum("erd,ekd->erk", h, W) + C[:, None, :]
                y0[l] = Y
            for j in range(K):
                Xj = X0[a:b].clone()
                Xj[ar.to(Xj.device), pc.to(Xj.device)] = torch.as_tensor(x_cf[j][a:b], device=Xj.device,
                                                                           dtype=Xj.dtype)
                lpj, _ = read(Xj, pc)
                lmj = log_marginals(np.exp(lpj), vocab)
                dts = {i: lmj[i] - lm0[i] for i in range(K) if i != j}
                # the exact filter's effects on the same rows: total, and the revision route (g held)
                qx = {i: np.exp(exact[j]["orig"][i][a:b]) for i in dts}
                dex = {i: exact[j]["total"][i][a:b] - exact[j]["orig"][i][a:b] for i in dts}
                drev = {i: exact[j]["fixed"][i][a:b] - exact[j]["orig"][i][a:b] for i in dts}
                for i, dt in dts.items():
                    add(("-", "-", i, j, "te"), fisher(np.exp(lm0[i]), dt, dt))
                    add(("-", "-", i, j, "m_tt"), fisher(qx[i], dt, dt))  # in the exact metric
                    add(("-", "-", i, j, "x_tot"), fisher(qx[i], dt, dex[i]))
                for label, (stages, nf) in clamps.items():
                    for direction in directions:
                        for kind, u in [("med", None), ("rnd", U)]:
                            def edit(stage, h, stages=stages, nf=nf, direction=direction, u=u):
                                l = str(stage)
                                if l not in stages:
                                    return h
                                W, C, Sw = probes[l]
                                v_ = Sw if direction == "pattern" else W
                                return clamp_edit(h.double(), W[:, :nf], C[:, :nf], v_[:, :nf], y0[l][..., :nf],
                                                  mask, u).to(h.dtype)
                            lpd, _ = read(Xj, pc, edit=edit)
                            lmd = log_marginals(np.exp(lpd), vocab)
                            for i, dt in dts.items():
                                dd = lmd[i] - lm0[i]
                                add((label, direction, i, j, kind), fisher(np.exp(lm0[i]), dd, dt))
                                if kind == "med":  # both parts against both exact routes (exact metric)
                                    dg = dex[i] - drev[i]
                                    add((label, direction, i, j, "x_rev"), fisher(qx[i], dd, drev[i]))
                                    add((label, direction, i, j, "x_dg"), fisher(qx[i], dd, dg))
                                    add((label, direction, i, j, "d_dd"), fisher(qx[i], dd, dd))
                                    add((label, direction, i, j, "x_g"), fisher(qx[i], dt - dd, dg))
                                    add((label, direction, i, j, "x_grev"), fisher(qx[i], dt - dd, drev[i]))
        for (l, direction, i, j, m), val in sums.items():
            if l == "-":
                continue
            for e in range(E):
                out.append(dict(step=step, member=e, layer=l, direction=direction, i=i, j=j, metric=m,
                                value=float(val[e] / R)))
        for (l, direction, i, j, m), val in sums.items():  # the total effect, once per layer/direction
            if l != "-":
                continue
            for lay in clamps:
                for direction in directions:
                    for e in range(E):
                        out.append(dict(step=step, member=e, layer=lay, direction=direction, i=i, j=j,
                                        metric=m, value=float(val[e] / R)))
        if not quiet:
            M = shares([r for r in out if r["step"] == step])
            msg = "  ".join(f"[{l}] {pooled_share(M, step, l, directions[0]):+.2f}" for l in clamps)
            print(f"  step {step:>8,}  mediated share ({directions[0]}): {msg}", flush=True)
    with open(run / "g_mediation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return run / "g_mediation.csv"


# ---------------------------------------------------------------------------
# Plot, summary, table
# ---------------------------------------------------------------------------

def load(run: Path) -> list[dict]:
    return list(csv.DictReader(open(run / "g_mediation.csv", encoding="utf-8")))


def factor_types(run: Path) -> list[str]:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    return ["Mess3" if f.get("type") == "mess3" else "Bloch" if f.get("type") == "bloch_walk" else f.get("type", "?")
            for f in cfg["process"]["factors"]]


def pair_groups(types: list[str]) -> dict[str, set]:
    """'Bloch <- Mess3' = the effect of a Mess3 part of the token on a Bloch factor's prediction."""
    out = {}
    for i, ti in enumerate(types):
        for j, tj in enumerate(types):
            if i != j:
                out.setdefault(f"{ti} <- {tj}", set()).add((i, j))
    return out


def readable(rows: list[dict]) -> dict[str, float]:
    best = {}
    for r in rows:
        if r["metric"] == "probe_r2":
            best[r["layer"]] = max(best.get(r["layer"], -np.inf), float(r["value"]))
    return best


def plot(run: Path, direction: str = "pattern") -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load(run)
    M = shares(rows)
    steps = sorted({k[0] for k in M if k[0] >= 0})
    r2 = readable(rows)
    layers = sorted([l for l in r2 if r2[l] >= MIN_PROBE_R2], key=int)
    dropped = sorted([l for l in r2 if r2[l] < MIN_PROBE_R2], key=int)
    if not steps or not layers:
        return None
    ex_share = pooled_share(M, -1, "-", "exact")
    groups = pair_groups(factor_types(run))
    cmap = plt.get_cmap("viridis")
    last = max(int(l) for l in r2)
    has_routes = any(r["metric"] == "x_rev" for r in rows)
    fig, ax = plt.subplots(1, 4 if has_routes else 3, figsize=(22 if has_routes else 17, 4.8))
    x = np.maximum(np.array(steps), 1)
    for l in layers:
        c = cmap(int(l) / max(1, last))
        name = "embeddings" if l == "0" else f"after block {l}"
        ax[0].plot(x, [pooled_share(M, s, l, direction) for s in steps], color=c, lw=1.8, label=f"g clamped {name}")
        ax[0].plot(x, [pooled_share(M, s, l, direction, "rnd") for s in steps], color=c, lw=1, ls=":")
    extra = [e for e in EXTRA if any(k[1] == e for k in M)]
    estyle = {"all": ("#d62728", "-"), "1+nl": ("#9467bd", "--"), "all+nl": ("#9467bd", "-")}
    ename = {"all": "g clamped after every block", "1+nl": "g, logit g, g(1-g) clamped after block 1",
             "all+nl": "g, logit g, g(1-g) clamped after every block"}
    for e in extra:
        c, ls = estyle[e]
        ax[0].plot(x, [pooled_share(M, s, e, direction) for s in steps], color=c, ls=ls, lw=2, label=ename[e])
    ax[0].axhline(ex_share, color="black", ls="--", lw=1.2, label=f"exact filter, g held ({ex_share:.2f})")
    ax[0].plot([], [], color="grey", ls=":", label="random edit of the same size")
    ax[0].set_ylabel("share of x_t,j's effect on factor i that goes away")
    ax[0].set_title("mediated by g (all pairs i != j, weighted by effect size)", fontsize=9)
    l1 = "1" if "1" in layers else layers[0]
    colors = plt.get_cmap("tab10")
    for n, (g, pairs) in enumerate(sorted(groups.items())):
        ax[1].plot(x, [pooled_share(M, s, l1, direction, pairs=pairs) for s in steps], color=colors(n), lw=1.6, label=g)
        ax[1].axhline(pooled_share(M, -1, "-", "exact", pairs=pairs), color=colors(n), ls="--", lw=0.9)
    ax[1].set_ylabel("mediated share")
    ax[1].set_title(f"by pair type, g clamped after block {l1} (dashed: exact filter)", fontsize=9)
    # size of the total effect and of its parts against the exact filter's
    te_ex = sum(d["te"] for k, d in M.items() if k[0] == -1)
    if has_routes:
        R_ = [routes(M, s, l1, direction) for s in steps]
        ax[2].plot(x, [r["size"] for r in R_], color="#257de0", lw=1.8, label="model: total effect")
        ax[2].plot(x, [r["outside_g"] for r in R_], color="#b5452f", lw=1.6, label="model: part outside g")
        ax[2].plot(x, [r["rest"] for r in R_], color="#b5452f", lw=1.2, ls=":",
                   label="… of it not along the exact revision route")
        ax[2].axhline(R_[-1]["exact_revision"], color="#b5452f", ls="--", lw=0.9,
                      label=f"exact: revision route ({R_[-1]['exact_revision']:.2f})")
        if np.isfinite(R_[-1]["neither"]):
            ax[2].plot(x, [r["neither"] for r in R_], color="black", lw=1.2, ls="-.",
                       label="model: along neither exact route (error)")
        ax[2].set_title(f"sizes in units of the exact total effect (g clamped after block {l1})", fontsize=9)
    else:
        ax[2].plot(x, [sum(d["te"] for k, d in M.items() if k[0] == s and k[1] == l1 and k[2] == direction) / te_ex
                       for s in steps], color="#257de0", lw=1.8, label="model / exact (Fisher size)")
        ax[2].set_title("how much the other factors' parts move factor i at all", fontsize=9)
    ax[2].axhline(1, color="grey", lw=0.6)
    ax[2].set_yscale("log")
    ax[2].set_ylabel("Fisher size, model / exact total effect")
    if has_routes:
        b = ax[3]
        b.plot(x, [r["cosine"] for r in R_], color="black", lw=1.8, label="cosine, model vs exact total effect")
        b.plot(x, [r["g_route"] for r in R_], color="#f47230", lw=1.6, label="exact g route carried by the g part")
        b.plot(x, [r["revision"] for r in R_], color="#00b894", lw=1.6,
               label="exact revision route carried outside g")
        if np.isfinite(R_[-1]["g_route_total"]):
            b.plot(x, [r["g_route_total"] for r in R_], color="#f47230", lw=1.1, ls=":",
                   label="exact g route carried anywhere (g part + outside)")
        for e in extra:
            c, ls = estyle[e]
            b.plot(x, [routes(M, s, e, direction)["g_route"] for s in steps], color=c, ls=ls, lw=1.3,
                   label=f"exact g route carried by the g part, {e}")
        for f, tgt, col, lab in [("fisher_split.csv", "frac:first order", "#257de0", "first-order fraction (fisher_split)"),
                                 ("noise_surprise.csv", "corr1", "#7f8c8d", "corr1 probe R² (final layer)")]:
            if (run / f).exists():
                acc = {}
                for r in csv.DictReader(open(run / f, encoding="utf-8")):
                    if r["target"] == tgt and r.get("layer", "final") == "final" and r.get("metric", "r2") in ("r2", ""):
                        acc.setdefault(int(r["step"]), []).append(float(r["value"]))
                if acc:
                    ss = sorted(acc)
                    b.plot(np.maximum(ss, 1), [np.mean(acc[k]) for k in ss], color=col, lw=1.1, ls="--", label=lab)
        b.set_ylim(-0.3, 1.4)
        b.axhline(0, color="grey", lw=0.6)
        b.axhline(1, color="grey", lw=0.6, ls=":")
        b.set_ylabel("regression coefficient / cosine / fraction")
        b.set_title(f"which routes, against the exact filter (block {l1})", fontsize=9)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("training step")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    for a in ax[:2]:
        a.set_ylim(-0.3, 1.1)
        a.axhline(0, color="grey", lw=0.6)
    left = ("; left out: " + ", ".join("embeddings" if l == "0" else f"after block {l}" for l in dropped)
            + f" (probe R² < {MIN_PROBE_R2:g})") if dropped else ""
    fig.suptitle(f"{run_label(run)}\nchange factor j's part of the last token; how much of the change in factor i's "
                 f"prediction goes through g? ({direction} direction){left}", fontsize=9)
    fig.tight_layout()
    path = run / "g_mediation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def summary(run: Path, direction: str = "pattern") -> dict:
    rows = load(run)
    M = shares(rows)
    steps = sorted({k[0] for k in M if k[0] >= 0})
    r2 = readable(rows)
    layers = sorted(r2, key=int)
    groups = pair_groups(factor_types(run))
    out = {"exact": pooled_share(M, -1, "-", "exact"),
           "exact by pair type": {g: pooled_share(M, -1, "-", "exact", pairs=p) for g, p in groups.items()},
           "last step": steps[-1] if steps else None, "by layer": {}}
    for l in layers:
        out["by layer"][l] = {
            "probe R2 (max)": r2[l],
            "mediated, last checkpoint": pooled_share(M, steps[-1], l, direction),
            "random, last checkpoint": pooled_share(M, steps[-1], l, direction, "rnd"),
            "by pair type, last checkpoint": {g: pooled_share(M, steps[-1], l, direction, pairs=p)
                                              for g, p in groups.items()},
            "over checkpoints": {s: pooled_share(M, s, l, direction) for s in steps},
            "routes over checkpoints": {s: routes(M, s, l, direction) for s in steps}}
    for e in [e for e in EXTRA if any(k[1] == e for k in M)]:
        out["by layer"][e] = {
            "mediated, last checkpoint": pooled_share(M, steps[-1], e, direction),
            "random, last checkpoint": pooled_share(M, steps[-1], e, direction, "rnd"),
            "over checkpoints": {s: pooled_share(M, s, e, direction) for s in steps},
            "routes over checkpoints": {s: routes(M, s, e, direction) for s in steps}}
    out = json.loads(json.dumps(out, default=float).replace("NaN", "null"))
    with open(run / "g_mediation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


TABLE_FIELDS = ["run", "factors", "K", "last_step", "mediated_block1", "mediated_best", "best_stage",
                "random_block1", "exact", "size_vs_exact", "cosine", "g_route", "revision", "outside_g", "rest",
                "exact_revision", "g_outside", "g_route_total", "revision_in_g", "neither", "check",
                "mediated_all", "mediated_1nl", "mediated_allnl", "g_route_all", "g_route_1nl", "g_route_allnl",
                "revision_allnl"]


def table_row(run: Path, name: str, direction: str = "pattern") -> dict:
    rows = load(run)
    M = shares(rows)
    steps = sorted({k[0] for k in M if k[0] >= 0})
    r2 = readable(rows)
    ok = [l for l in r2 if r2[l] >= MIN_PROBE_R2]
    S = steps[-1]
    by = {l: pooled_share(M, S, l, direction) for l in ok}
    best = max(by, key=lambda l: by[l]) if by else ""
    te_ex = sum(d["te"] for k, d in M.items() if k[0] == -1)
    te = sum(d["te"] for k, d in M.items() if k[0] == S and k[1] == "1" and k[2] == direction)
    types = factor_types(run)
    out = dict(run=name, factors="+".join(types), K=len(types), last_step=S,
               mediated_block1=pooled_share(M, S, "1", direction), mediated_best=by.get(best, float("nan")),
               best_stage=best, random_block1=pooled_share(M, S, "1", direction, "rnd"),
               exact=pooled_share(M, -1, "-", "exact"), size_vs_exact=te / te_ex if te_ex else float("nan"))
    rt = routes(M, S, "1", direction)
    out.update({k: float(rt[k]) for k in ["cosine", "g_route", "revision", "outside_g", "rest", "exact_revision",
                                          "g_outside", "g_route_total", "revision_in_g", "neither", "check"]})
    for e, tag in [("all", "all"), ("1+nl", "1nl"), ("all+nl", "allnl")]:
        out[f"mediated_{tag}"] = pooled_share(M, S, e, direction)
        out[f"g_route_{tag}"] = float(routes(M, S, e, direction)["g_route"])
    out["revision_allnl"] = float(routes(M, S, "all+nl", direction)["revision"])
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def study_table(docs: Path) -> Path:
    lines = [table_row(f.parent, f.parent.relative_to(docs).as_posix()) for f in sorted(docs.rglob("g_mediation.csv"))]
    out = docs / "g_mediation_runs.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        w.writeheader()
        w.writerows(lines)
    return out


SCATTER_SKIP = {"plateau": "Mess3 factors only: no Bayes-like cross-factor effect (cosine < 0.1)",
                "unigram": "noise skewed over whole tokens; still in or just past the unigram phase"}


def _interp_log(steps: list[int], src: dict[int, list[float]]) -> np.ndarray:
    ks = sorted(src)
    return np.interp(np.log(np.maximum(steps, 1)), np.log(np.maximum(ks, 1)), [np.mean(src[k]) for k in ks])


def revision_points(docs: Path, min_step: int = 500) -> list[dict]:
    """Per run (except SCATTER_SKIP) and checkpoint >= min_step: the exact revision route carried
    outside g (block 1), next to the first-order fraction (fisher_split.csv) and the corr1 probe's R^2
    (noise_surprise.csv, final and concat), interpolated in log step to the checkpoint."""
    out = []
    for f in sorted(docs.rglob("g_mediation.csv")):
        run = f.parent
        name = run.relative_to(docs).as_posix()
        if name.split("/")[0] in SCATTER_SKIP or not (run / "fisher_split.csv").exists():
            continue
        M = shares(load(run))
        steps = [s for s in sorted({k[0] for k in M if k[0] >= min_step})]
        R = {s: routes(M, s, "1", "pattern") for s in steps}
        steps = [s for s in steps if np.isfinite(R[s]["revision"])]
        if not steps:
            continue
        fs = {}
        for r in csv.DictReader(open(run / "fisher_split.csv", encoding="utf-8")):
            if r["target"] == "frac:first order":
                fs.setdefault(int(r["step"]), []).append(float(r["value"]))
        probes = {"final": {}, "concat": {}}
        if (run / "noise_surprise.csv").exists():
            for r in csv.DictReader(open(run / "noise_surprise.csv", encoding="utf-8")):
                if r["target"] == "corr1" and r["metric"] == "r2" and r["layer"] in probes:
                    probes[r["layer"]].setdefault(int(r["step"]), []).append(float(r["value"]))
        fo = _interp_log(steps, fs)
        c = {k: (_interp_log(steps, v) if v else np.full(len(steps), np.nan)) for k, v in probes.items()}
        for n, s in enumerate(steps):
            out.append(dict(run=name, step=s, revision=R[s]["revision"], g_route=R[s]["g_route"],
                            first_order=float(fo[n]), corr1_final=float(c["final"][n]),
                            corr1_concat=float(c["concat"][n])))
    return out


def revision_scatter(docs: Path) -> Path | None:
    """<docs>/g_mediation_revision.png (+ .csv): the exact revision route carried outside g against
    the first-order fraction and against corr1's probe R^2, every run's checkpoints joined in order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = revision_points(docs)
    if not pts:
        return None
    with open(docs / "g_mediation_revision.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pts[0]))
        w.writeheader()
        w.writerows(pts)
    runs = sorted({p["run"] for p in pts})
    names = dict(zip(runs, run_labels([docs / r for r in runs])))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.2))
    y = np.array([p["revision"] for p in pts])
    for a, key, lab in [(ax[0], "first_order", "first-order fraction of the model's output (fisher_split)"),
                        (ax[1], "corr1_concat", "corr1 probe R² (concat of all layers; noise_surprise)")]:
        x = np.array([p[key] for p in pts])
        within = []
        for n, r in enumerate(runs):
            sel = [p for p in pts if p["run"] == r]
            xr, yr = np.array([p[key] for p in sel]), np.array([p["revision"] for p in sel])
            a.plot(xr, yr, "-o", color=cmap(n % 20), ms=3.5, lw=1, label=names[r])
            a.plot(xr[-1:], yr[-1:], "s", color=cmap(n % 20), ms=7, mec="k")
            ok = np.isfinite(xr)
            if ok.sum() >= 4 and np.std(xr[ok]) > 0:
                within.append(np.corrcoef(xr[ok], yr[ok])[0, 1])
        ok = np.isfinite(x)
        rho = np.corrcoef(x[ok], y[ok])[0, 1]
        k, b = np.polyfit(x[ok], y[ok], 1)
        xx = np.linspace(np.nanmin(x), np.nanmax(x), 2)
        a.plot(xx, k * xx + b, color="k", ls="--", lw=1, label=f"fit: {k:.2f} x + {b:.2f}")
        if key == "first_order":
            a.plot(xx, xx, color="grey", ls=":", lw=1, label="y = x")
        a.set_title(f"all checkpoints ≥ 500: r = {rho:.2f}; within runs: median r = {np.median(within):.2f} "
                    f"({len(within)} runs)", fontsize=9)
        a.set_xlabel(lab)
        a.set_ylabel("exact revision route carried outside g (block 1)")
        a.axhline(0, color="grey", lw=0.6)
        a.axhline(1, color="grey", lw=0.6, ls=":")
        a.grid(alpha=0.3)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    left = " | ".join(SCATTER_SKIP.values())
    fig.suptitle("does the part of the cross-factor effect outside g carry the corrected marginals? "
                 "(squares: last checkpoint)\nleft out: " + left, fontsize=9)
    fig.tight_layout(rect=(0, 0.02 + 0.027 * -(-len(lab) // 3), 1, 1))
    path = docs / "g_mediation_revision.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def export(run: Path, index: dict[str, Path]) -> Path | None:
    name = run_name(run)
    dest = index.get(name) if name else None
    if dest is None:
        print(f"{run}: no docs folder with run name {name!r}; results stay in the run folder")
        return None
    files = [run / f for f in OUTPUTS if (run / f).exists()]
    for p in files:
        shutil.copy2(p, dest / p.name)
    print(f"{run}: exported {len(files)} files -> {dest}", flush=True)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, or folders to search for runs "
                                            "(default: every run exported to --docs)")
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"))
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--directions", default="pattern", help=f"from {DIRECTIONS}")
    ap.add_argument("--rows", type=int, default=20_000, help="probe rows; also caps the held-out rows")
    ap.add_argument("--med-rows", type=int, default=2000, help="counterfactual rows per checkpoint")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw from g_mediation.csv")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--table", action="store_true", help="only write <docs>/g_mediation_runs.csv")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    directions = [d.strip() for d in a.directions.split(",") if d.strip()]
    if set(directions) - set(DIRECTIONS):
        raise SystemExit(f"directions from {DIRECTIONS}")
    if a.table:
        print(f"wrote {study_table(Path(a.docs))}")
        print(f"wrote {revision_scatter(Path(a.docs))}")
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
            spec = yaml.safe_load(open(run / "config.yaml"))["process"]
            if not (a.export_only or a.plot_only):
                if (run / "g_mediation.csv").exists() and not a.force:
                    print(f"{run}: already done (--force recomputes)")
                elif not (run / "checkpoints").is_dir():
                    print(f"{run}: no checkpoints, skipped")
                    continue
                elif not float(spec.get("noise", 0) or 0) or spec.get("type") != "product":
                    print(f"{run}: not a noisy product; skipped")
                    continue
                else:
                    if torch is None:
                        raise ImportError("computing needs torch (plotting and export do not)")
                    if device is None:
                        device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                    process_run(run, device, directions, a.rows, a.med_rows, a.test_frac, a.ridge, a.quiet)
            if (run / "g_mediation.csv").exists():
                if not a.export_only:
                    p = plot(run, directions[0])
                    summary(run, directions[0])
                    print(f"{run}: wrote {p}", flush=True)
                if not a.no_export:
                    export(run, index)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
