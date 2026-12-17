"""PCA of the residual stream over training, and the probed factor geometry, from saved checkpoints:
the analogues of Figs. 2 and 12 of Shai et al. (2026), *Transformers learn factored representations*.

    python scripts/paper5_pca_geometry.py                       # every run exported to docs/5-factor
    python scripts/paper5_pca_geometry.py runs/paper5_noise/eps0.5        # one run
    python scripts/paper5_pca_geometry.py runs/paper5_noise               # every run below a folder
    python scripts/paper5_pca_geometry.py RUN --plot-only       # redraw from the saved npz files
    python scripts/paper5_pca_geometry.py --grid-only           # only the overview of all exported runs
    python scripts/paper5_pca_geometry.py --grid-only --gif     # ... and its animation (needs no torch)
    python scripts/paper5_pca_geometry.py RUN --plot-only --gif # also the animation over training
    python scripts/paper5_pca_geometry.py --add-kl              # add strip (f) to the exported gifs, from
                                                                # metrics.csv (needs no torch, no run folders)

For a product process (optionally behind the Eq. 33 noisy channel) with weight checkpoints
(checkpoints/step_*.pt) this rebuilds the run's evaluation set and, at every weight checkpoint and
for every member, takes the residual stream at one layer (default `final`: after the last block,
before the final LayerNorm) on all (sequence, position) rows except the BOS position (as in the
paper's App. E-F; with BOS the first input position is one fixed point off the belief manifold):

  spectrum   eigenvalues of the activation covariance, i.e. CEV(k) and n95 (paper App. F)
  geometry   at one checkpoint (default the last): an affine probe from activations to every factor's
             belief (marginal of the exact joint belief; Mess3: simplex, Bloch Walk: 3-dim predictive
             vector in the paper code's coordinates (1, a, b) / 3, drawn as the disc (a, b) / 3), fit
             on a training split, held-out predictions kept for plotting
  vary-one   at the same checkpoint (paper App. H.1.1, Fig. 14d), for uncoupled product processes:
             for each factor, --vary-configs fixed configurations of the other factors' sub-token
             sequences, each with --vary-reps sequences of the varied factor (clean per-factor
             sequences, no noisy channel); activations mean-centred within each configuration and
             position, PCA; the top 2 PCs are the factor's subspace. Then an affine regression from
             the eval-set activations projected onto those 2 PCs to the factor's belief (third
             column of (a), with the vary-one n95 of the factor)

Theory curves come from PCA of the same rows of the exact beliefs: `factored` = all factor
marginals concatenated (the factored / direct-sum representation, paper Fig. 2b "Factored"),
`joint` = the full joint belief (tensor-product representation, "Joint"). n95 of these depends on
the relative scale of each factor's coordinates, so they are computed in the coordinates of the
paper's code (fwh_core), which give its "Factored (10)" and "Joint (135)": Bloch Walk states as
(1, a, b) / 3 (fwh_core normalises GHMM states against the eigenvector 3 e_1) instead of this
repo's (1 - a - b, a, b) (bsg/processes.bloch_walk); HMM factors are unchanged. Only these two
reference spectra use the paper's coordinates; the probes in (a) use this repo's.

Outputs (run folder):
  pca_spectra.npz           checkpoint steps, activation eigenvalues (checkpoint, member, d), theory
                            eigenvalues (small; exported)
  pca_geometry_points.npz   true and probed factor beliefs on held-out rows (run folder only)
  pca_geometry.png          Fig. 2 analogue: (a) factor geometry, theory vs probed activations
                            (all directions; and from the 2 vary-one PCs of the factor),
                            (b) CEV over training with factored / joint predictions,
                            (c) n95 over training (checkpoints; plus the dense eval-step n95 from
                            metrics.csv, which includes the BOS position, as a faint line),
                            with pca_vary_one.npz (d) vary-one n95 per factor at every checkpoint,
                            pooled over configurations and within one, and (e) its R2 from 2 PCs
  pca_geometry.gif          (--gif) the same figure animated over training, frames log-spaced in step:
                            (a) from the probe snapshots the run saved at every evaluation step
                            (snapshots/, final layer, ~1000 held-out points, BOS rows dropped; the
                            probe was fit during training), (b) CEV curves of the weight checkpoints
                            reached so far, the latest in bold, (c) a marker moving along n95;
                            with pca_vary_one.npz a third column in (a): the vary-one regression of
                            the latest weight checkpoint (changes only at checkpoints).
                            For the 3 Mess3 + 2 Bloch runs (has_kl_strip) also, below the rest, (f) KL
                            to each reference predictor from metrics.csv (the `refs` panel of
                            curves.png, but for the shown member only), dots at the current step
  pca_vary_one.npz          vary-one at every weight checkpoint: per factor n95 (pooled over the
                            configurations, as the PCs are), n95_within (median over configurations
                            of the n95 within one: if the factor's subspace turns with the other
                            factors, pooled >> within; if the factor alone spans many directions,
                            within is large too), R2, and the predictions on the probe-snapshot rows
                            (or held-out rows if the rebuilt eval set does not match training's)
                            (~1 MB; exported); theory_{factored,joint}_{n95,within}: the same two
                            n95 of the exact beliefs (all factor marginals concatenated; the joint
                            belief) on the same vary-one inputs, drawn in red in (d). Computed from the
                            config alone, and added to an older pca_vary_one.npz by any call that
                            reaches the run (e.g. --plot-only)
pca_spectra.npz, pca_vary_one.npz, pca_geometry.png and pca_geometry.gif are copied to the docs
folder whose config.yaml has the same run name. Afterwards, docs/5-factor/pca_cev_grid.png (Fig. 12 analogue) shows the CEV panel of every
exported run that has pca_spectra.npz, with one step colour scale for all panels; with --gif also
docs/5-factor/pca_cev_grid.gif, the grid on one log-spaced step clock (each run frozen after its
last checkpoint).

The eval set is rebuilt with the run's seed as in scripts/paper5_loglinear_probes.py (same set as in
training when run on the same kind of device). Runs with existing pca_spectra.npz are skipped
(--force recomputes).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from paper5_loglinear_probes import docs_index, run_name, runs_from_docs, torch  # noqa: E402

if torch is not None:
    from paper5_loglinear_probes import activations  # noqa: E402

    from bsg.analysis import _fit_affine, _r2  # noqa: E402
    from bsg.beliefs import TorchProcess, make_eval_set  # noqa: E402
    from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
from bsg.processes import build_process  # noqa: E402

SPECTRA = "pca_spectra.npz"
POINTS = "pca_geometry_points.npz"
FIGURE = "pca_geometry.png"
GIF = "pca_geometry.gif"
VARY = "pca_vary_one.npz"
GRID = "pca_cev_grid.png"
GRID_GIF = "pca_cev_grid.gif"
EXPORTS = [SPECTRA, VARY, FIGURE, GIF]
THEORY_COLOR = "#d1495b"


# ---------------------------------------------------------------------------
# Computing
# ---------------------------------------------------------------------------

def spectrum(X) -> np.ndarray:
    """Eigenvalues (descending, >= 0) of the covariance of the rows of X (float64)."""
    Xc = X - X.mean(0)
    lam = torch.linalg.eigvalsh(Xc.T @ Xc / max(1, len(X) - 1)).flip(0).clamp_min(0)
    return lam.cpu().numpy()


def cev(lam: np.ndarray) -> np.ndarray:
    """CEV(k) for k = 0..len(lam) (CEV(0) = 0)."""
    c = np.cumsum(lam) / max(float(np.sum(lam)), 1e-300)
    return np.concatenate([[0.0], c])


def n_for(lam: np.ndarray, p: float = 0.95) -> int:
    """Number of principal components for a fraction p of the variance (k*_p, paper Eq. 35)."""
    c = cev(lam)[1:]
    return int(np.sum(c < p - 1e-12)) + 1


# bsg/processes.bloch_walk: this repo's Bloch Walk states are eta' = eta S, with S @ 1 = e_1
_BLOCH_S = np.array([[1.0, 0, 0], [-1.0, 1, 0], [-1.0, 0, 1]])


def paper_maps(cfg: dict) -> list:
    """Per factor of a product process, the linear map from this repo's state coordinates to those
    of the paper's code: Bloch Walk eta' -> eta' S^-1 / 3 = (1, a, b) / 3; None = unchanged."""
    spec = cfg["process"]
    if spec.get("type") != "product":
        return []
    return [np.linalg.inv(_BLOCH_S) / 3 if f.get("type") == "bloch_walk" else None for f in spec["factors"]]


def _joint_to_paper(joint, dims: list, maps: list):
    """Joint beliefs (..., prod dims) with each factor's map (paper_maps) applied to its axis of the
    belief tensor (also when the joint belief is entangled)."""
    lead = joint.shape[:-1]
    nl = len(lead)
    x = joint.reshape(*lead, *dims)
    for i, m in enumerate(maps):
        if m is not None:
            M = torch.tensor(m, dtype=joint.dtype, device=joint.device)
            x = torch.movedim(torch.movedim(x, nl + i, -1) @ M, -1, nl + i)
    return x.reshape(*lead, -1)


def theory_spectra(cfg: dict, joint, factors: list) -> dict:
    """Reference spectra in the paper code's coordinates. joint: (R, prod d_f) joint beliefs;
    factors: per-factor marginals [(R, d_f)] (empty for non-product processes); float64 tensors.
    The map acts on each factor's axis of the joint belief tensor (also when it is entangled)."""
    maps = paper_maps(cfg)
    if factors and len(maps) == len(factors) and any(m is not None for m in maps):
        joint = _joint_to_paper(joint, [f.shape[1] for f in factors], maps)
        factors = to_paper(cfg, factors)
    th = {"joint": spectrum(joint)}
    if factors:
        th["factored"] = spectrum(torch.cat(factors, 1))
    return th


def factor_kinds(cfg: dict) -> list[str]:
    """How each factor is drawn: 'simplex' for a 3-state HMM (barycentric coordinates), 'bloch' for
    a Bloch Walk in the paper's coordinates (1, a, b) / 3 (drawn as (a, b) / 3), else 'pca'."""
    spec = cfg["process"]
    if spec.get("type") != "product":
        return []
    out = []
    for f in spec["factors"]:
        p = build_process(f)
        out.append("bloch" if f.get("type") == "bloch_walk" else
                   "simplex" if p.is_hmm and p.n_states == 3 else "pca")
    return out


def to_paper(cfg: dict, Ys: list) -> list:
    """Per-factor beliefs [(R, d_f)] (torch or numpy) in the paper code's coordinates."""
    maps = paper_maps(cfg)
    if len(maps) != len(Ys):
        return list(Ys)
    out = []
    for y, m in zip(Ys, maps):
        if m is None:
            out.append(y)
        elif isinstance(y, np.ndarray):
            out.append(y @ m.astype(y.dtype))
        else:
            out.append(y @ torch.tensor(m, dtype=y.dtype, device=y.device))
    return out


def vary_one_inputs(cfg: dict, f: int, n_conf: int, n_rep: int, device, generator):
    """Vary-one dataset for factor f (paper App. H.1.1): n_conf fixed configurations of the other
    factors' sub-token sequences, each combined with n_rep independent sequences of factor f.
    Clean per-factor sequences (no noisy channel: corrupting the joint token would vary every
    factor). Returns model inputs (n_conf * n_rep, ctx), configuration-major."""
    from bsg.beliefs import align, n_tokens_for
    spec = cfg["process"]
    bos, ctx = bool(cfg["data"]["bos"]), int(cfg["data"]["ctx_len"])
    T = n_tokens_for(ctx, bos)
    procs = [TorchProcess(build_process(fs), device) for fs in spec["factors"]]
    x = torch.zeros(n_conf * n_rep, T, dtype=torch.long, device=device)
    radix = 1
    for i, tp_i in enumerate(procs):
        if i == f:
            z = tp_i.sample(n_conf * n_rep, T, generator=generator)
        else:
            z = tp_i.sample(n_conf, T, generator=generator).repeat_interleave(n_rep, 0)
        x += radix * z
        radix *= tp_i.V
    inputs, _, _ = align(x, bos, radix)
    return inputs


def vary_one_rows(run: Path, tg: dict, K: int, n: int, L: int, bos: bool, device, fallback):
    """Eval-set rows for the per-checkpoint vary-one geometry: the probe-snapshot rows (BOS dropped),
    so the gif's columns show the same points, if the rebuilt eval set matches the one training
    saved (same kind of device); else `fallback`. Returns (rows, 'snapshot' | 'held-out')."""
    files = sorted((run / "snapshots").glob("step_*.npz"))
    if files:
        sn = np.load(files[0])
        r = sn["rows"]
        r = r[(r % L) != 0] if bos else r
        cand = torch.as_tensor(r, device=device)
        same = all(np.allclose(tg[f"factor{f}"].reshape(n * L, -1)[cand].float().cpu().numpy(),
                               sn[f"true/factor{f}"][(sn["rows"] % L) != 0 if bos else slice(None)], atol=1e-3)
                   for f in range(K) if f"true/factor{f}" in sn.files)
        if same:
            return cand, "snapshot"
        print(f"{run}: rebuilt eval set differs from the snapshots'; vary-one gif column uses held-out rows")
    return fallback, "held-out"


def _n95_batched(lam):
    """n_for(lam) over the last axis of a tensor of descending eigenvalues."""
    c = lam.cumsum(-1) / lam.sum(-1, keepdim=True).clamp_min(1e-30)
    return (c < 0.95 - 1e-12).sum(-1) + 1


def vary_one_bases(model, cfg: dict, layer: str, n_conf: int, n_rep: int, device, seed: int, k: int = 2):
    """Per factor: the top-k principal directions of the activations from its vary-one dataset,
    mean-centred within each configuration and position (paper App. H.1.1). Returns
    ([(E, D, k)] bases, (E, K) n95 of the vary-one activations pooled over configurations,
    (E, K) median over configurations of the n95 within one configuration). Pooled >> within means
    the factor's subspace turns with the other factors; within large means the factor alone already
    spans many directions."""
    from types import SimpleNamespace
    bos = bool(cfg["data"]["bos"])
    K = len(cfg["process"]["factors"])
    g = torch.Generator(device=device).manual_seed(seed + 30_000)
    bases, n95, within = [], np.zeros((model.E, K), dtype=int), np.zeros((model.E, K))
    for f in range(K):
        inp = vary_one_inputs(cfg, f, n_conf, n_rep, device, g)
        n, L = inp.shape
        rows = torch.arange(n * L, device=device)
        X = activations(model, SimpleNamespace(inputs=inp), rows, [layer])[0][layer]  # (E, n*L, D)
        X = X.reshape(model.E, n_conf, n_rep, L, -1)
        X = X - X.mean(2, keepdim=True)
        X = X[:, :, :, int(bos):]  # the BOS position is identical across a configuration
        Xw = X.reshape(model.E, n_conf, -1, X.shape[-1])
        for e in range(model.E):
            lw = torch.linalg.eigvalsh(Xw[e].transpose(1, 2) @ Xw[e] / max(1, Xw.shape[2] - 1))
            within[e, f] = float(_n95_batched(lw.flip(-1).clamp_min(0)).double().median())
        X = X.reshape(model.E, -1, X.shape[-1])
        Q = []
        for e in range(model.E):
            C = X[e].T @ X[e] / max(1, X.shape[1] - 1)
            lam, V = torch.linalg.eigh(C)
            lam, V = lam.flip(0).clamp_min(0), V.flip(1)
            Q.append(V[:, :k])
            n95[e, f] = n_for(lam.cpu().numpy())
        bases.append(torch.stack(Q))
    return bases, n95, within


def _vary_n95(X, n_conf: int, n_rep: int):
    """X (n_conf * n_rep, L, D), configuration-major -> (n95 pooled over configurations, median n95
    within one), after centring within each configuration and position."""
    X = X.reshape(n_conf, n_rep, X.shape[1], -1)
    X = (X - X.mean(1, keepdim=True)).reshape(n_conf, -1, X.shape[-1])
    lw = torch.linalg.eigvalsh(X.transpose(1, 2) @ X).flip(-1).clamp_min(0)
    Xp = X.reshape(-1, X.shape[-1])
    lp = torch.linalg.eigvalsh(Xp.T @ Xp).flip(0).clamp_min(0)
    return n_for(lp.cpu().numpy()), float(_n95_batched(lw).double().median())


def vary_one_theory(cfg: dict, n_conf: int, n_rep: int, device, seed: int) -> dict:
    """Reference for the vary-one n95: the same vary-one inputs as vary_one_bases (same seed; the
    same sequences on the same kind of device), but the exact beliefs instead of activations, in the
    paper code's coordinates (float64). Per factor, n95 pooled and within one configuration of
    `factored` (all factor marginals concatenated) and `joint` (the joint belief). Returns
    {factored_n95, factored_within, joint_n95, joint_within}, each (K,)."""
    from bsg.beliefs import factor_marginals
    spec = cfg["process"]
    bos = bool(cfg["data"]["bos"])
    tp = TorchProcess(build_process(spec), device)
    dims = [build_process(f).n_states for f in spec["factors"]]
    maps = paper_maps(cfg)
    K = len(dims)
    g = torch.Generator(device=device).manual_seed(seed + 30_000)
    out = {k: np.zeros(K) for k in ["factored_n95", "factored_within", "joint_n95", "joint_within"]}
    for f in range(K):
        inp = vary_one_inputs(cfg, f, n_conf, n_rep, device, g)
        # beliefs at the input positions (align()), without the BOS position as in vary_one_bases
        b = tp.filter(inp[:, 1:] if bos else inp)[:, 1:]
        series = {"factored": torch.cat(to_paper(cfg, factor_marginals(b, dims)), -1),
                  "joint": _joint_to_paper(b, dims, maps)}
        for name, X in series.items():
            out[f"{name}_n95"][f], out[f"{name}_within"][f] = _vary_n95(X, n_conf, n_rep)
    return out


def add_vary_theory(folder: Path, device) -> None:
    """Add the exact-belief references (vary_one_theory, as theory_*) to a folder's pca_vary_one.npz,
    with the design stored there. Needs only the config, no checkpoints."""
    cfg = yaml.safe_load(open(folder / "config.yaml"))
    with np.load(folder / VARY) as z:
        vo = {k: z[k] for k in z.files}
    n_conf, n_rep = (int(v) for v in vo["design"])
    th = vary_one_theory(cfg, n_conf, n_rep, device, cfg["seed"])
    vo.update({f"theory_{k}": v for k, v in th.items()})
    np.savez_compressed(folder / VARY, **vo)


def process_run(run: Path, device, layer: str, n_rows: int, test_frac: float, ridge: float,
                geometry_step: int | None, n_points: int, quiet: bool, vary_conf: int = 256,
                vary_rep: int = 32):
    cfg = yaml.safe_load(open(run / "config.yaml"))
    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    if not cks:
        raise FileNotFoundError(f"no checkpoints/step_*.pt in {run}")
    tp = TorchProcess(build_process(cfg["process"]), device)
    dc, ec, tc = cfg["data"], cfg["eval"], cfg["train"]
    bos, ctx = bool(dc["bos"]), int(dc["ctx_len"])
    ev = make_eval_set(tp, int(ec["n_sequences"]), ctx, bos, seed=cfg["seed"] + 20_000)
    n, L = ev.inputs.shape
    flat = torch.arange(n * L, device=device)
    keep = flat[(flat % L) >= (1 if bos else 0)]  # drop the BOS position
    perm = torch.randperm(len(keep), generator=torch.Generator().manual_seed(cfg["seed"]))
    rows = keep[perm[: min(n_rows, len(keep))].to(device)]
    R = len(rows)
    n_tr = int(R * (1 - test_frac))
    tr, te = slice(0, n_tr), slice(n_tr, R)

    tg = ev.probe_targets
    K = sum(1 for k in tg if k.startswith("factor") and k[6:].isdigit())
    Ys = [tg[f"factor{f}"].reshape(n * L, -1)[rows].double() for f in range(K)]
    th = theory_spectra(cfg, tg["belief"].reshape(n * L, -1)[rows].double(), Ys)
    Ys = to_paper(cfg, Ys)  # probe targets for (a): Bloch Walks in the paper's coordinates
    spec = cfg["process"]
    vary_one = bool(K) and spec.get("type") == "product" and not spec.get("couplings") and vary_conf > 0
    if K:
        Y = torch.cat(Ys, 1)
        splits = np.cumsum([0] + [y.shape[1] for y in Ys])
    if not quiet:
        msg = ", ".join(f"{k} n95 {n_for(v)}" for k, v in th.items())
        print(f"{run}: {R:,} rows (BOS dropped), {len(cks)} checkpoints, theory {msg}", flush=True)
    if vary_one:  # rows on which the per-checkpoint vary-one geometry is kept (for the gif)
        vrows, vsource = vary_one_rows(run, tg, K, n, L, bos, device, rows[te][:1000])
        Yv = to_paper(cfg, [tg[f"factor{f}"].reshape(n * L, -1)[vrows].double() for f in range(K)])
        Rv = len(vrows)
        vary = {"steps": [], "n95": [], "n95_within": [], "r2": [], **{f"pred{f}": [] for f in range(K)}}
        if not quiet:
            print(f"  vary-one at every checkpoint, kept on {Rv} {vsource} rows", flush=True)

    torch.set_float32_matmul_precision("highest")
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tp.V + int(bos), tp.V, ctx,
                                int(tc["n_seeds"]), seed=cfg["seed"]).to(device).eval()
    ck_steps = [int(c.stem.split("_")[1]) for c in cks]
    gi = len(cks) - 1 if geometry_step is None else int(np.argmin(np.abs(np.array(ck_steps) - geometry_step)))
    steps, lams, points = [], [], None
    for i, ck in enumerate(cks):
        state = torch.load(ck, map_location=device)
        model.load_state_dict(state["model"])
        step = int(state["step"])
        acts, _ = activations(model, ev, torch.cat([rows, vrows]) if vary_one else rows, [layer])
        X = acts[layer][:, :R]
        steps.append(step)
        lams.append(np.stack([spectrum(X[e]) for e in range(model.E)]))
        if vary_one:  # App. H.1.1 / Fig. 14d at this checkpoint: regress from each factor's 2 vary-one PCs
            Xv = acts[layer][:, R:]
            bases, vn95, vwithin = vary_one_bases(model, cfg, layer, vary_conf, vary_rep, device, cfg["seed"])
            vr2 = np.zeros((model.E, K))
            vpred = [np.zeros((model.E, Rv, Ys[f].shape[1]), dtype=np.float16) for f in range(K)]
            vfit = {}
            for f in range(K):
                for e in range(model.E):
                    W, b0 = _fit_affine(X[e][tr] @ bases[f][e], Ys[f][tr], ridge)
                    vfit[f, e] = (W, b0)
                    vr2[e, f] = _r2(Ys[f][te], X[e][te] @ bases[f][e] @ W + b0)
                    vpred[f][e] = (Xv[e] @ bases[f][e] @ W + b0).cpu().numpy().astype(np.float16)
            vary["steps"].append(step)
            vary["n95"].append(vn95)
            vary["n95_within"].append(vwithin)
            vary["r2"].append(vr2)
            for f in range(K):
                vary[f"pred{f}"].append(vpred[f])
        if i == gi and K:
            S = min(n_points, R - n_tr)
            points = {"step": step, "kinds": np.array(factor_kinds(cfg)), "r2": np.zeros((model.E, K)),
                      "coords": "paper code (fwh_core): Bloch Walk (1, a, b) / 3"}
            for f in range(K):
                points[f"true{f}"] = Ys[f][te][:S].float().cpu().numpy()
                points[f"pred{f}"] = np.zeros((model.E, S, Ys[f].shape[1]), dtype=np.float32)
            for e in range(model.E):
                W, b0 = _fit_affine(X[e][tr], Y[tr], ridge)
                Yh = X[e][te] @ W + b0
                for f in range(K):
                    a, b = splits[f], splits[f + 1]
                    points["r2"][e, f] = _r2(Y[te, a:b], Yh[:, a:b])
                    points[f"pred{f}"][e] = Yh[:S, a:b].float().cpu().numpy()
            if vary_one:  # the same vary-one fits, on the held-out points of (a)
                points.update(vary_r2=vr2, vary_n95=vn95, vary_design=np.array([vary_conf, vary_rep]))
                for f in range(K):
                    points[f"vary{f}"] = np.stack([
                        (X[e][te][:S] @ bases[f][e] @ vfit[f, e][0] + vfit[f, e][1]).float().cpu().numpy()
                        for e in range(model.E)])
        if not quiet:
            msg = f"  step {step:>9,}  n95 " + " ".join(str(n_for(l)) for l in lams[-1])
            if vary_one:
                msg += ("  | vary-one n95 " + " ".join(map(str, vn95[0])) + " (within one configuration "
                        + " ".join(f"{v:g}" for v in vwithin[0]) + "), R2 from 2 PCs "
                        + " ".join(f"{v:.2f}" for v in vr2[0]))
            print(msg, flush=True)
    np.savez_compressed(run / SPECTRA, steps=np.array(steps), lam=np.stack(lams), layer=layer,
                        name=cfg.get("name", run.name), rows=R,
                        theory_coords="paper code (fwh_core): Bloch Walk (1, a, b) / 3",
                        **{f"theory_{k}": v for k, v in th.items()})
    if points is not None:
        np.savez_compressed(run / POINTS, **points)
    if vary_one:
        np.savez_compressed(run / VARY, steps=np.array(vary["steps"]), n95=np.stack(vary["n95"]),
                            n95_within=np.stack(vary["n95_within"]), r2=np.stack(vary["r2"]), rows=vrows.cpu().numpy(), source=vsource,
                            design=np.array([vary_conf, vary_rep]),
                            **{f"true{f}": Yv[f].float().cpu().numpy() for f in range(K)},
                            **{f"pred{f}": np.stack(vary[f"pred{f}"]) for f in range(K)})
    return run / SPECTRA


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def factor_colors(K: int):
    plt = _plt()
    cmap = plt.get_cmap("plasma")
    return [cmap(0.08 + 0.82 * i / max(1, K - 1)) for i in range(K)]


def _step_norm(max_step: int):
    from matplotlib.colors import LogNorm
    return LogNorm(vmin=1, vmax=max(10, max_step))


def draw_cev(ax, sp, member: int, norm, cmap, dmax: int = 64, colorbar: bool = True):
    """CEV curves at every checkpoint (colour = log step), with factored / joint predictions.
    Returns [(step, line)] for the checkpoint curves."""
    plt = _plt()
    steps, lam = sp["steps"], sp["lam"]
    k = np.arange(lam.shape[2] + 1)
    lines = []
    for s, l in zip(steps, lam[:, member]):
        (ln,) = ax.plot(k, cev(l), color=cmap(norm(max(int(s), 1))), lw=1.1, alpha=0.9)
        lines.append((int(s), ln))
    for name, label in [("factored", "Factored"), ("joint", "Joint")]:
        key = f"theory_{name}"
        if key in sp.files:
            c = cev(sp[key])
            ax.plot(np.arange(len(c)), c, ls="--", color=THEORY_COLOR, lw=1.2)
            kk = min(n_for(sp[key], 0.8 if name == "joint" else 0.95), dmax - 16)
            ax.text(kk + 1.5, c[kk] - (0.03 if name == "joint" else 0.07), f"{label} ({n_for(sp[key])})",
                    color=THEORY_COLOR, fontsize=7, va="top")
    ax.set(xlim=(0, dmax), ylim=(0, 1.02), xlabel="Dimension", ylabel="Cumulative variance")
    if colorbar:
        cax = ax.inset_axes([0.48, 0.12, 0.47, 0.05])
        cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=6, pad=1)
        cb.ax.xaxis.set_label_position("top")
        cb.set_label("Training step", fontsize=7, labelpad=2)
    return lines


def _projector(true, kind):
    """2D map for a factor's beliefs: barycentric for a simplex, else the top two principal
    components of the true beliefs (fixed by the true beliefs, so predictions share the axes)."""
    if kind == "simplex":
        corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
        return lambda y: y @ corners
    if kind == "bloch":  # paper coordinates (1, a, b) / 3: the disc is (a, b) / 3
        return lambda y: y[:, 1:3]
    mu = true.mean(0)
    _, _, Vh = np.linalg.svd(true - mu, full_matrices=False)
    P = Vh[:2].T
    return lambda y: (y - mu) @ P


def _style_geometry_axes(a, t2):
    lo, hi = t2.min(0), t2.max(0)
    pad = 0.12 * (hi - lo + 1e-9)
    a.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    a.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    a.set_aspect("equal")
    a.patch.set_visible(False)  # its white background would cover the y labels of the panels to the right
    a.set_xticks([])
    a.set_yticks([])
    for s_ in a.spines.values():
        s_.set_visible(False)


def _right_axes(fig, cell, vary: bool):
    """Axes (b), (c) stacked, and with vary-one results (d), (e) side by side below them."""
    if not vary:
        right = cell.subgridspec(2, 1, hspace=0.42)
        return fig.add_subplot(right[0]), fig.add_subplot(right[1]), None, None
    right = cell.subgridspec(3, 1, hspace=0.62, height_ratios=[1.25, 1, 1])
    low = right[2].subgridspec(1, 2, wspace=0.32)
    return (fig.add_subplot(right[0]), fig.add_subplot(right[1]),
            fig.add_subplot(low[0]), fig.add_subplot(low[1]))


def draw_vary_panels(ax_d, ax_e, vo, member: int, cols, xmax=None):
    """(d) vary-one n95 per factor at every weight checkpoint: pooled over the configurations of the
    other factors (solid; the 2 PCs come from this) and the median within one configuration
    (dashed; absent in older pca_vary_one.npz). (e) R2 of the affine regression from the factor's
    2 vary-one PCs to its belief (held-out rows)."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
    xs = np.maximum(vo["steps"], 0.5)
    K = vo["n95"].shape[2]
    within = vo["n95_within"][:, member] if "n95_within" in vo.files else None
    for f in range(K):
        kw = dict(color=cols[f], lw=1.3, marker="o", ms=2.5)
        ax_d.plot(xs, vo["n95"][:, member, f], **kw)
        if within is not None:
            ax_d.plot(xs, within[:, f], color=cols[f], lw=1.0, ls="--")
        ax_e.plot(xs, vo["r2"][:, member, f], label=f"$F_{f}$", **kw)
    hi = max(vo["n95"][:, member].max(), within.max() if within is not None else 0)
    if "theory_joint_n95" in vo.files:  # exact beliefs on the same inputs (median over factors)
        for name, label in [("factored", "exact factored"), ("joint", "exact joint")]:
            p, w = (float(np.median(vo[f"theory_{name}_{k}"])) for k in ("n95", "within"))
            ax_d.axhline(p, color=THEORY_COLOR, lw=0.9)
            if within is not None:
                ax_d.axhline(w, color=THEORY_COLOR, lw=0.9, ls="--")
            if within is None or p == w:
                ax_d.text(0.5, p, f"{label} ({p:g})", color=THEORY_COLOR, fontsize=6, va="bottom")
            else:
                ax_d.text(0.5, p, f"{label}, pooled ({p:g})", color=THEORY_COLOR, fontsize=6, va="bottom")
                ax_d.text(0.5, w, f"{label}, within ({w:g})", color=THEORY_COLOR, fontsize=6, va="top")
            hi = max(hi, p)
    ax_d.set(xscale="log", yscale="log", ylim=(0.4, hi * 2.2), xlabel="Training step",
             ylabel="Dimensions for 95%")
    ax_d.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 50, 100, 200]))
    ax_d.yaxis.set_major_formatter(ScalarFormatter())
    ax_d.yaxis.set_minor_locator(NullLocator())
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    if within is not None:
        ax_d.legend(handles=[Line2D([], [], color="#555", lw=1.3, label="pooled over configurations"),
                             Line2D([], [], color="#555", lw=1.0, ls="--", label="within one (median)")],
                    fontsize=6, loc="lower right", frameon=False)
    lo = float(np.nanmin(vo["r2"][:, member]))
    ax_e.set(xscale="log", ylim=(max(-0.2, min(0.0, lo) - 0.03), 1.02), xlabel="Training step",
             ylabel="R² from 2 PCs")
    ax_e.legend(fontsize=6, loc="upper left", frameon=False, ncol=1, handlelength=1.2)
    for a in (ax_d, ax_e):
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
        if xmax is not None:
            a.set_xlim(0.4, xmax)
    ax_d.set_title("(d) vary-one n95 per factor", fontsize=9, loc="left")
    ax_e.set_title("(e) vary-one R² per factor", fontsize=9, loc="left")


def plot_run(run: Path, member: int = 0):
    """Fig. 2 analogue for one run. Returns the png path."""
    plt = _plt()
    from matplotlib.gridspec import GridSpec

    from bsg.plot import load_metrics, mean_series, series

    sp = np.load(run / SPECTRA)
    pts = np.load(run / POINTS) if (run / POINTS).exists() else None
    cfg = yaml.safe_load(open(run / "config.yaml"))
    K = len(pts["kinds"]) if pts is not None else 0
    vary = pts is not None and "vary0" in pts.files
    vo = np.load(run / VARY) if (run / VARY).exists() else None
    ncol = 3 if vary else 2
    nrow = max(K, 2)
    fig = plt.figure(figsize=(10.5 + 1.6 * (ncol - 2), max(7.0 if vo is not None else 5.6, 1.5 * nrow)))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[0.5 * ncol, 1.75], wspace=0.1)
    left = outer[0].subgridspec(nrow, ncol, wspace=0.05, hspace=0.12)
    ax_b, ax_c, ax_d, ax_e = _right_axes(fig, outer[1], vo is not None)
    cmap = plt.get_cmap("viridis_r")
    steps = sp["steps"]
    norm = _step_norm(int(steps.max()))

    # (a) factor geometry
    if pts is not None:
        cols = factor_colors(K)
        kw = dict(s=0.6, linewidths=0, alpha=0.5, rasterized=True)
        for f in range(K):
            true, pred = pts[f"true{f}"].astype(float), pts[f"pred{f}"][member].astype(float)
            proj = _projector(true, str(pts["kinds"][f]))
            t2, p2 = proj(true), proj(pred)
            ax_t, ax_p = fig.add_subplot(left[f, 0]), fig.add_subplot(left[f, 1])
            ax_t.scatter(t2[:, 0], t2[:, 1], color=cols[f], **kw)
            ax_p.scatter(p2[:, 0], p2[:, 1], color=cols[f], **kw)
            axes = [ax_t, ax_p]
            ax_t.set_ylabel(f"$F_{f}$", rotation=0, labelpad=12, fontsize=10, va="center")
            ax_p.set_xlabel(f"held-out R² {pts['r2'][member, f]:.3f}", fontsize=6.5, color="#555", labelpad=1)
            if vary:
                ax_v = fig.add_subplot(left[f, 2])
                v2 = proj(pts[f"vary{f}"][member].astype(float))
                ax_v.scatter(v2[:, 0], v2[:, 1], color=cols[f], **kw)
                ax_v.set_xlabel(f"R² = {pts['vary_r2'][member, f]:.3f}, vary-one n95 = {pts['vary_n95'][member, f]}",
                                fontsize=6.5, color="#555", labelpad=1)
                axes.append(ax_v)
            for a in axes:
                _style_geometry_axes(a, t2)
            if f == 0:
                ax_t.set_title("Theory", fontsize=9)
                ax_p.set_title(f"Activations\n(step {int(pts['step']):,})", fontsize=9)
                if vary:
                    ax_v.set_title("2 vary-one PCs\n(App. H.1.1)", fontsize=9)
        fig.text(0.02, 0.98, "(a)", fontsize=11, weight="bold", va="top")

    # (b) CEV over training
    draw_cev(ax_b, sp, member, norm, cmap)
    ax_b.set_title(f"(b) CEV of the residual stream ({sp['layer']}), member {member}", fontsize=9, loc="left")

    # (c) n95 over training
    xs = np.maximum(steps, 0.5)
    mcol = ["#1b4f72", "#5dade2", "#7d3c98", "#af7ac5"]
    for e in range(sp["lam"].shape[1]):
        ax_c.plot(xs, [n_for(l) for l in sp["lam"][:, e]], marker="o", ms=3.5, lw=1.6,
                  color=mcol[e % len(mcol)], label=f"member {e} (weight checkpoints, BOS dropped)")
    if (run / "metrics.csv").exists() and str(sp["layer"]) == "final":
        rows = load_metrics(run)
        final = str(int(cfg["model"]["n_layers"]))
        s = series(rows, "n95", final, "")
        if s:
            st, vals = mean_series(s)
            ax_c.plot(np.maximum(st, 0.5), vals.mean(0), color="#888", lw=0.9, alpha=0.8,
                      label="every eval step, member mean (BOS included)")
    for name, label in [("factored", "Factored"), ("joint", "Joint")]:
        key = f"theory_{name}"
        if key in sp.files:
            v = n_for(sp[key])
            ax_c.axhline(v, ls="--", color=THEORY_COLOR, lw=1.1)
            ax_c.text(xs.min(), v, f"{label} ({v})", color=THEORY_COLOR, fontsize=7, ha="left", va="bottom")
    ax_c.set(xscale="log", xlabel="Training step", ylabel="Dimensions for 95%", ylim=(0, None))
    ax_c.set_ylim(0, ax_c.get_ylim()[1] * 1.1)  # room for the Joint label above its line
    ax_c.legend(fontsize=6.5, loc="upper right", bbox_to_anchor=(1, 0.9), frameon=False)
    ax_c.set_title("(c) effective dimension over training", fontsize=9, loc="left")
    if vo is not None:
        draw_vary_panels(ax_d, ax_e, vo, member, factor_colors(vo["n95"].shape[2]), xmax=ax_c.get_xlim()[1])
    fig.suptitle(f"{cfg.get('name', run.name)}: eps = {cfg['process'].get('noise', 0) or 0}", fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.9, bottom=0.08 if vo is None else 0.07)
    path = run / FIGURE
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def pick_frames(steps, n_frames: int) -> list[int]:
    """Indices of about n_frames log-spaced steps (always the first and the last). Evaluation steps
    are dense at the start (every step up to eval.dense_until), so this also thins those out."""
    logs = np.log(np.maximum(steps, 0.5))
    want = np.log(np.geomspace(1, max(2, np.max(steps)), max(2, n_frames - 1)))
    return sorted({0, len(steps) - 1} | {int(np.argmin(np.abs(logs - w))) for w in want})


def _frame_files(run: Path, n_frames: int):
    """Snapshot files and steps of the gif frames (pick_frames)."""
    files = sorted((run / "snapshots").glob("step_*.npz"))
    if not files:
        raise FileNotFoundError(f"no snapshots/step_*.npz in {run}")
    steps = np.array([int(f.stem.split("_")[1]) for f in files])
    pick = pick_frames(steps, n_frames)
    return [files[i] for i in pick], steps[pick]


def log_time_durations(steps, mean_ms: int, hold_ms: int, min_ms: int = 40, max_ms: int = 1500) -> list[int]:
    """Frame durations proportional to the gap in log(step) to the next frame, so playback time is
    uniform in log(step) (step 0 counts as 0.5); total about mean_ms per frame; last frame held."""
    x = np.log(np.maximum(np.asarray(steps, float), 0.5))
    if len(x) < 2 or x[-1] <= x[0]:
        return [mean_ms] * (len(x) - 1) + [hold_ms]
    d = mean_ms * len(x) * np.diff(x) / (x[-1] - x[0])
    return [int(v) for v in np.clip(np.round(d / 10) * 10, min_ms, max_ms)] + [hold_ms]


def quantize_shared(images, colors: int = 255, n_sample: int = 8):
    """Quantize RGB frames to ONE palette (taken from up to n_sample evenly spaced frames), without
    dithering, so a pixel that does not change keeps its exact colour in every frame. A palette per
    frame makes static gradients (the step colorbar) flicker as the rest of the frame changes.
    White (the background) is exact and left out of the cut, so that all other entries go to the
    lines and markers."""
    from PIL import Image

    idx = sorted({int(round(i)) for i in np.linspace(0, len(images) - 1, min(n_sample, len(images)))})
    px = np.concatenate([np.asarray(images[i].convert("RGB")).reshape(-1, 3) for i in idx])
    px = px[px.min(1) < 255]
    if not len(px):
        px = np.zeros((1, 3), np.uint8)
    cut = Image.fromarray(px[None]).quantize(colors=colors - 1, method=Image.Quantize.MEDIANCUT)
    pal = Image.new("P", (1, 1))
    entries = [255, 255, 255] + cut.getpalette()[: 3 * (colors - 1)]
    entries += entries[:3] * (256 - len(entries) // 3)
    pal.putpalette(entries)
    out = []
    for im in images:
        index = np.array(im.quantize(palette=pal, dither=Image.Dither.NONE))
        index[np.asarray(im.convert("RGB")).min(-1) == 255] = 0  # PIL's matching is approximate
        q = Image.fromarray(index)
        q.putpalette(entries)
        out.append(q)
    return out


def save_gif(out: Path, frames: list, steps, frame_ms: int, hold_ms: int) -> Path:
    """RGB frames -> gif with one palette, playback uniform in log(step)."""
    frames = quantize_shared(frames)
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=log_time_durations(steps, frame_ms, hold_ms))
    return out


KL_STRIP_IN = 2.5  # height of strip (f) in inches


def has_kl_strip(cfg: dict) -> bool:
    """Runs whose gif gets strip (f): for now only the 3 Mess3 + 2 Bloch Walk processes."""
    types = sorted(f.get("type") for f in cfg["process"].get("factors", []))
    return types == ["bloch_walk"] * 2 + ["mess3"] * 3


def gif_size(cfg: dict, vary: bool) -> tuple[float, float]:
    """Gif figure size in inches without strip (f)."""
    K = len(cfg["process"].get("factors", []))
    return 12.1 if vary else 10.5, max(7.0 if vary else 5.6, 1.5 * max(K, 2))


def kl_strip(run: Path, member: int, fsteps, width: float, dpi: int) -> list:
    """(f) KL(ref || model) to each reference predictor over training for one member, from metrics.csv:
    one RGB image per frame, the whole curves with a line and dots moving to the frame's step."""
    plt = _plt()
    from PIL import Image

    from bsg.plot import draw_refs, load_metrics

    rows = [r for r in load_metrics(run) if r["metric"] == "kl" and r["member"] == member]
    if not rows:
        raise KeyError(f"{run}/metrics.csv has no KL rows for member {member}")
    fig, ax = plt.subplots(figsize=(width, KL_STRIP_IN), dpi=dpi)
    fig.subplots_adjust(left=0.075, right=0.79, top=0.89, bottom=0.19)
    draw_refs(ax, {"rows": rows})
    dots = []
    for ln in list(ax.lines):
        if ln.get_linestyle() != "None":  # references known only at weight checkpoints have no line
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            dots.append((ax.plot([], [], "o", ms=6, color=ln.get_color(), zorder=5)[0], np.log(x), np.log(y)))
    vline = ax.axvline(0.5, color=THEORY_COLOR, lw=1, alpha=0.7)
    ax.set(xlim=(0.4, max(np.max(fsteps), 10) * 1.3), xlabel="Training step", ylabel="KL(ref || model)  [nats/token]")
    ax.set_title(f"(f) KL to each reference predictor, member {member} (low = model behaves like it)",
                 fontsize=9, loc="left")
    ax.title.set_text("")  # draw_refs' centred title
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False)
    out = []
    for step in fsteps:
        x = max(step, 0.5)
        vline.set_xdata([x, x])
        for dot, lx, ly in dots:
            dot.set_data([x], [np.exp(np.interp(np.log(x), lx, ly))])
        fig.canvas.draw()
        out.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    return out


def stack_below(top: list, bottom: list) -> list:
    """Frame by frame, each bottom image under its top image."""
    from PIL import Image
    out = []
    for a, b in zip(top, bottom, strict=True):
        im = Image.new("RGB", (a.width, a.height + b.height), "white")
        im.paste(a, (0, 0))
        im.paste(b, (0, a.height))
        out.append(im)
    return out


def add_kl_strip(folder: Path, member: int = 0, n_frames: int = 120, frame_ms: int = 110, hold_ms: int = 2500,
                 dpi: int = 72) -> Path:
    """Put strip (f) below the frames of an existing pca_geometry.gif (replacing an earlier strip), so
    the probe snapshots on the training machine are not needed. A gif does not store its steps: they
    are picked from the evaluation steps in metrics.csv as plot_gif picks them from the snapshots
    (one per evaluation), and checked against the gif's frame count and durations, which encode them."""
    from PIL import Image

    from bsg.plot import load_metrics

    cfg = yaml.safe_load(open(folder / "config.yaml"))
    steps = np.array(sorted({r["step"] for r in load_metrics(folder) if r["metric"] == "kl" and r["target"] == "bayes"}))
    fsteps = steps[pick_frames(steps, n_frames)]
    width, height = gif_size(cfg, (folder / VARY).exists())
    size = int(width * dpi), int(height * dpi)
    frames, durations = [], []
    with Image.open(folder / GIF) as gif:
        if gif.width != size[0] or gif.height < size[1]:
            raise ValueError(f"{folder / GIF} is {gif.size}, expected {size} at {dpi} dpi; was it drawn with other options?")
        for i in range(gif.n_frames):
            gif.seek(i)
            durations.append(gif.info["duration"])
            frames.append(gif.convert("RGB").crop((0, 0, *size)))
    if durations != log_time_durations(fsteps, frame_ms, hold_ms):
        raise ValueError(f"{folder / GIF}: its frames are not at the evaluation steps of metrics.csv "
                         f"({len(frames)} frames, {len(fsteps)} expected); redraw it with --plot-only --gif")
    return save_gif(folder / GIF, stack_below(frames, kl_strip(folder, member, fsteps, width, dpi)),
                    fsteps, frame_ms, hold_ms)


def plot_gif(run: Path, member: int = 0, n_frames: int = 120, frame_ms: int = 110, hold_ms: int = 2500,
             dpi: int = 72):
    """Fig. 2 analogue animated over training, frames log-spaced in step. Returns the gif path."""
    plt = _plt()
    from matplotlib.gridspec import GridSpec
    from PIL import Image

    from bsg.plot import load_metrics, mean_series, series

    cfg = yaml.safe_load(open(run / "config.yaml"))
    ctx, bos = int(cfg["data"]["ctx_len"]), bool(cfg["data"]["bos"])
    final = str(int(cfg["model"]["n_layers"]))
    files, fsteps = _frame_files(run, n_frames)
    first = np.load(files[0])
    if final not in [str(x) for x in first["layers"]]:
        raise KeyError(f"snapshots have no final-layer ({final}) predictions; layers: {list(first['layers'])}")
    K = sum(1 for k in first.files if k.startswith("true/factor") and k[11:].isdigit())
    if K == 0:
        raise KeyError("snapshots have no per-factor targets")
    keep = (first["rows"] % ctx) != 0 if bos else np.ones(len(first["rows"]), bool)
    kinds = factor_kinds(cfg)
    trues = to_paper(cfg, [first[f"true/factor{f}"].astype(float)[keep] for f in range(K)])
    projs = [_projector(trues[f], kinds[f]) for f in range(K)]
    sp = np.load(run / SPECTRA) if (run / SPECTRA).exists() else None
    vo = np.load(run / VARY) if (run / VARY).exists() else None
    vproj = projs  # vary-one points are in paper coordinates already; same axes as the theory column
    ncol = 3 if vo is not None else 2

    nrow = max(K, 2)
    size = gif_size(cfg, vo is not None)
    fig = plt.figure(figsize=size, dpi=dpi)
    outer = GridSpec(1, 2, figure=fig, width_ratios=[0.5 * ncol, 1.75], wspace=0.1)
    left = outer[0].subgridspec(nrow, ncol, wspace=0.05, hspace=0.12)
    ax_b, ax_c, ax_d, ax_e = _right_axes(fig, outer[1], vo is not None)
    cols = factor_colors(K)
    kw = dict(s=3, linewidths=0, alpha=0.7)
    scat, r2_labels, vscat, vlabels = [], [], [], []
    for f in range(K):
        t2 = projs[f](trues[f])
        ax_t, ax_p = fig.add_subplot(left[f, 0]), fig.add_subplot(left[f, 1])
        ax_t.scatter(t2[:, 0], t2[:, 1], color=cols[f], **kw)
        scat.append(ax_p.scatter(t2[:, 0], t2[:, 1], color=cols[f], **kw))
        axes = [ax_t, ax_p]
        if vo is not None:
            ax_v = fig.add_subplot(left[f, 2])
            vscat.append(ax_v.scatter(t2[:, 0], t2[:, 1], color=cols[f], **kw))
            vlabels.append(ax_v.set_xlabel("", fontsize=6.5, color="#555", labelpad=1))
            axes.append(ax_v)
        for a in axes:
            _style_geometry_axes(a, t2)
        ax_t.set_ylabel(f"$F_{f}$", rotation=0, labelpad=12, fontsize=10, va="center")
        r2_labels.append(ax_p.set_xlabel("", fontsize=6.5, color="#555", labelpad=1))
        if f == 0:
            ax_t.set_title("Theory", fontsize=9)
            ax_p.set_title("Activations\n(snapshot probe)", fontsize=9)
            if vo is not None:
                ax_v.set_title("2 vary-one PCs (H.1.1)\nweight checkpoints", fontsize=9)
    fig.text(0.02, 0.98, "(a)", fontsize=11, weight="bold", va="top")

    # (b) CEV: checkpoint curves appear as training passes them
    cmap = plt.get_cmap("viridis_r")
    cev_lines = []
    if sp is not None:
        norm = _step_norm(int(max(sp["steps"].max(), fsteps.max())))
        k = np.arange(sp["lam"].shape[2] + 1)
        for s_, lam in zip(sp["steps"], sp["lam"][:, member]):
            (ln,) = ax_b.plot(k, cev(lam), color=cmap(norm(max(int(s_), 1))), lw=1.1, visible=False)
            cev_lines.append((int(s_), ln))
        for name, label in [("factored", "Factored"), ("joint", "Joint")]:
            key = f"theory_{name}"
            if key in sp.files:
                c = cev(sp[key])
                ax_b.plot(np.arange(len(c)), c, ls="--", color=THEORY_COLOR, lw=1.2)
                kk = min(n_for(sp[key], 0.8 if name == "joint" else 0.95), 48)
                ax_b.text(kk + 1.5, c[kk] - (0.03 if name == "joint" else 0.07), f"{label} ({n_for(sp[key])})",
                          color=THEORY_COLOR, fontsize=7, va="top")
        ax_b.set(xlim=(0, 64), ylim=(0, 1.02), xlabel="Dimension", ylabel="Cumulative variance")
        cax = ax_b.inset_axes([0.48, 0.12, 0.47, 0.05])
        cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=6, pad=1)
        cb.ax.xaxis.set_label_position("top")
        cb.set_label("Training step", fontsize=7, labelpad=2)
        cb_marker = cax.axvline(1, color="#d1495b", lw=2)
        ax_b.set_title(f"(b) CEV at the weight checkpoints so far ({sp['layer']}), member {member}",
                       fontsize=9, loc="left")
    else:
        cb_marker = None
        ax_b.axis("off")
        ax_b.text(0.5, 0.5, f"no {SPECTRA}: run without --plot-only first", ha="center", color="#888")

    # (c) n95 with a moving marker
    dense = None
    if (run / "metrics.csv").exists():
        s = series(load_metrics(run), "n95", final, "")
        if s:
            st, vals = mean_series(s)
            dense = (np.maximum(st, 0.5), vals.mean(0))
            ax_c.plot(*dense, color="#888", lw=1.0, label="every eval step, member mean (BOS included)")
    if sp is not None:
        ax_c.plot(np.maximum(sp["steps"], 0.5), [n_for(l) for l in sp["lam"][:, member]], marker="o", ms=3.5,
                  lw=1.4, color="#1b4f72", label=f"member {member} (weight checkpoints, BOS dropped)")
        for name, label in [("factored", "Factored"), ("joint", "Joint")]:
            key = f"theory_{name}"
            if key in sp.files:
                v = n_for(sp[key])
                ax_c.axhline(v, ls="--", color=THEORY_COLOR, lw=1.1)
                ax_c.text(0.5, v, f"{label} ({v})", color=THEORY_COLOR, fontsize=7, ha="left", va="bottom")
    vline = ax_c.axvline(0.5, color="#d1495b", lw=1, alpha=0.7)
    (dot,) = ax_c.plot([], [], "o", ms=8, color="#d1495b", zorder=5)
    ax_c.set(xscale="log", xlabel="Training step", ylabel="Dimensions for 95%", ylim=(0, None),
             xlim=(0.4, max(fsteps.max(), 10) * 1.3))
    ax_c.set_ylim(0, ax_c.get_ylim()[1] * 1.1)  # room for the Joint label above its line
    ax_c.legend(fontsize=6.5, loc="upper right", bbox_to_anchor=(1, 0.9), frameon=False)
    ax_c.set_title("(c) effective dimension over training", fontsize=9, loc="left")
    vlines = [vline]
    if vo is not None:  # (d), (e): whole curves, with the step line moving over them
        draw_vary_panels(ax_d, ax_e, vo, member, cols, xmax=ax_c.get_xlim()[1])
        vlines += [a.axvline(0.5, color="#d1495b", lw=1, alpha=0.7) for a in (ax_d, ax_e)]
    title = fig.suptitle("", fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.9, bottom=0.08 if vo is None else 0.07)
    eps = cfg["process"].get("noise", 0) or 0

    frames = []
    for path, step in zip(files, fsteps):
        sn = np.load(path)
        preds = to_paper(cfg, [sn[f"pred/{final}/factor{f}"][member].astype(float)[keep] for f in range(K)])
        for f in range(K):
            pred = preds[f]
            scat[f].set_offsets(projs[f](pred))
            ss_res = ((trues[f] - pred) ** 2).sum()
            ss_tot = ((trues[f] - trues[f].mean(0)) ** 2).sum()
            r2_labels[f].set_text(f"R² {1 - ss_res / max(ss_tot, 1e-30):.3f}")
        reached = [(s_, ln) for s_, ln in cev_lines if s_ <= step]
        for s_, ln in cev_lines:
            ln.set_visible(s_ <= step)
            ln.set_linewidth(0.9)
            ln.set_alpha(0.55)
        if reached:
            reached[-1][1].set_linewidth(2.4)
            reached[-1][1].set_alpha(1.0)
        if vo is not None:  # latest weight checkpoint reached
            j = int(np.searchsorted(vo["steps"], step, side="right")) - 1
            for f in range(K):
                if j < 0:
                    vscat[f].set_offsets(np.empty((0, 2)))
                    vlabels[f].set_text("")
                    continue
                vscat[f].set_offsets(vproj[f](vo[f"pred{f}"][j, member].astype(float)))
                vlabels[f].set_text(f"R² = {vo['r2'][j, member, f]:.3f}, n95 = {vo['n95'][j, member, f]}"
                                    f" (step {int(vo['steps'][j]):,})")
        if cb_marker is not None:
            cb_marker.set_xdata([max(step, 1)] * 2)
        x = max(step, 0.5)
        for v_ in vlines:
            v_.set_xdata([x, x])
        if dense is not None:
            dot.set_data([x], [np.interp(np.log(x), np.log(dense[0]), dense[1])])
        title.set_text(f"{cfg.get('name', run.name)}: eps = {eps}    step {int(step):,}")
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        frames.append(img)
    plt.close(fig)
    if has_kl_strip(cfg) and (run / "metrics.csv").exists():
        frames = stack_below(frames, kl_strip(run, member, fsteps, size[0], dpi))
    return save_gif(run / GIF, frames, fsteps, frame_ms, hold_ms)


def factors_label(process: dict) -> str:
    """Short name of a product process's factors, e.g. '3 Mess3 + 2 Bloch' or '2 Bloch (β = 1.5)'.
    Parameters are only named when they differ from the paper's (Mess3 x 0.15, alpha 0.6; Bloch Walk
    alpha 1, beta 3)."""
    names = {"mess3": "Mess3", "bloch_walk": "Bloch"}
    default = {"mess3": {"x": 0.15, "alpha": 0.6}, "bloch_walk": {"alpha": 1.0, "beta": 3.0}}
    groups = {}  # (type, non-default params) -> count, in order of appearance
    for f in process.get("factors", []):
        kind = f["type"]
        extra = tuple(sorted((k, v) for k, v in f.items()
                             if k not in ("type", "name") and default.get(kind, {}).get(k) != v))
        groups[(kind, extra)] = groups.get((kind, extra), 0) + 1
    greek = {"alpha": "α", "beta": "β"}
    parts = []
    for (kind, extra), n in groups.items():
        p = f"{n} {names.get(kind, kind)}"
        if extra:
            p += " (" + ", ".join(f"{greek.get(k, k)} = {v:g}" for k, v in extra) + ")"
        parts.append(p)
    return " + ".join(parts) or process.get("type", "?")


def _grid_runs(docs: Path):
    """[(factors label, eps, spectra)] for every exported run with pca_spectra.npz."""
    out = []
    for name, folder in docs_index(docs).items():
        if (folder / SPECTRA).exists():
            proc = yaml.safe_load(open(folder / "config.yaml"))["process"]
            eps = proc.get("noise") or 0
            out.append((factors_label(proc), eps, np.load(folder / SPECTRA)))
    return out


def _grid_figure(found, member: int, ncols: int, title: str, dpi: int = 100):
    """Grid of CEV panels on one step colour scale. Returns (fig, axes, [lines per run], norm, cmap,
    colorbar axes)."""
    plt = _plt()
    cmap = plt.get_cmap("viridis_r")
    norm = _step_norm(max(int(sp["steps"].max()) for _, _, sp in found))
    ncols = min(ncols, len(found))
    nr = int(np.ceil(len(found) / ncols))
    H = 2.95 * nr + 1.65  # inches; margins below are fixed in inches
    W = max(3.7 * ncols, 6.5)
    fig, axs = plt.subplots(nr, ncols, figsize=(W, H), squeeze=False, dpi=dpi)
    lines = []
    for a, (rel, eps, sp) in zip(axs.flat, found):
        lines.append(draw_cev(a, sp, member, norm, cmap, colorbar=False))
        a.tick_params(labelsize=8)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
    for a in axs.flat[len(found):]:
        a.axis("off")
    fig.subplots_adjust(left=0.6 / W, right=1 - 0.15 / W, top=1 - 0.75 / H, bottom=1.25 / H, hspace=0.36, wspace=0.2)
    cax = fig.add_axes([0.12, 0.35 / H, 0.4, 0.1 / H])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Training step (same scale in every panel)", fontsize=8)
    fig.legend([plt.Line2D([], [], ls="--", color=THEORY_COLOR, lw=1.2)],
               ["exact beliefs, factored or joint\n(in brackets: dimensions for 95%)"], loc="center left",
               bbox_to_anchor=(0.58, 0.45 / H), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, y=1 - 0.22 / H)
    fig._grid_title_y = 1 - 0.22 / H
    return fig, list(axs.flat[:len(found)]), lines, norm, cmap, cax


def plot_grid(docs: Path, member: int = 0, ncols: int = 4):
    """Fig. 12 analogue: the CEV panel of every exported run with pca_spectra.npz."""
    plt = _plt()
    found = _grid_runs(docs)
    if not found:
        print(f"no {SPECTRA} under {docs}; no grid drawn")
        return None
    fig, axs, _, _, _, _ = _grid_figure(
        found, member, ncols, "CEV of the residual stream over training (dashed: factored and joint belief "
        f"predictions), member {member}")
    for a, (rel, eps, sp) in zip(axs, found):
        a.set_title(f"{rel}, ε = {eps:g}: final n95 = {n_for(sp['lam'][-1, member])}", fontsize=8)
    path = docs / GRID
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_grid_gif(docs: Path, member: int = 0, ncols: int = 4, n_frames: int = 90, frame_ms: int = 110,
                  hold_ms: int = 3000, dpi: int = 72):
    """The grid animated on one log-spaced step clock: each panel shows the checkpoint curves its run
    has reached (latest in bold) and its current n95; a run that ended earlier stays frozen at its
    last checkpoint (title greyed, 'done')."""
    plt = _plt()
    from PIL import Image
    found = _grid_runs(docs)
    if not found:
        print(f"no {SPECTRA} under {docs}; no grid gif drawn")
        return None
    fig, axs, lines, norm, cmap, cax = _grid_figure(
        found, member, ncols, "", dpi=dpi)
    marker = cax.axvline(1, color=THEORY_COLOR, lw=2.5)
    top = max(int(sp["steps"].max()) for _, _, sp in found)
    clock = np.concatenate([[0], np.geomspace(1, top, max(2, n_frames - 1))])
    frames = []
    for t in clock:
        for a, (rel, eps, sp), lns in zip(axs, found, lines):
            reached = [(s_, ln) for s_, ln in lns if s_ <= t]
            for s_, ln in lns:
                ln.set_visible(s_ <= t)
                ln.set_linewidth(0.9)
                ln.set_alpha(0.55)
            if reached:
                reached[-1][1].set_linewidth(2.4)
                reached[-1][1].set_alpha(1.0)
            i = len(reached) - 1
            cur = n_for(sp["lam"][max(i, 0), member])
            done = t >= int(sp["steps"].max())
            a.set_title(f"{rel}, ε = {eps:g}: n95 = {cur}" + ("  (done)" if done else ""), fontsize=8,
                        color="#999" if done else "#000")
        marker.set_xdata([max(t, 1)] * 2)
        fig.suptitle(f"CEV of the residual stream over training, member {member}    step {int(round(t)):,}",
                     fontsize=10, y=fig._grid_title_y)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        frames.append(img)
    plt.close(fig)
    return save_gif(docs / GRID_GIF, frames, clock, frame_ms, hold_ms)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def export(run: Path, index: dict[str, Path]) -> Path | None:
    name = run_name(run)
    dest = index.get(name) if name else None
    if dest is None:
        print(f"{run}: no docs folder with run name {name!r}; results stay in the run folder")
        return None
    for f in EXPORTS:
        if (run / f).exists():
            shutil.copy2(run / f, dest / f)
    print(f"{run}: exported -> {dest}", flush=True)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, or folders to search for runs "
                                            "(default: every run exported to --docs)")
    ap.add_argument("--docs", default=str(ROOT / "docs" / "5-factor"),
                    help="where exported runs live (searched recursively)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="out_dir of the training runs")
    ap.add_argument("--no-export", action="store_true", help="do not copy results to the docs folders")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--layer", default="final", help="final, concat, or a layer index (0 = embeddings)")
    ap.add_argument("--rows", type=int, default=100_000, help="max (sequence, position) rows (BOS excluded)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--geometry-step", type=int, default=None,
                    help="checkpoint for panel (a): the nearest weight checkpoint (default: last)")
    ap.add_argument("--points", type=int, default=12_000, help="held-out points kept per factor for (a)")
    ap.add_argument("--vary-configs", type=int, default=256,
                    help="vary-one (App. H.1.1): fixed configurations of the other factors (0 = skip)")
    ap.add_argument("--vary-reps", type=int, default=32, help="vary-one: sequences of the varied factor per configuration")
    ap.add_argument("--member", type=int, default=0, help="member shown in (a), (b) and the grid")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--grid-only", action="store_true")
    ap.add_argument("--gif", action="store_true", help="also write pca_geometry.gif (from snapshots/)")
    ap.add_argument("--add-kl", action="store_true",
                    help="only add the KL strip (f) to existing pca_geometry.gif files of 3 Mess3 + 2 Bloch runs "
                         "(default: those exported to --docs), from metrics.csv")
    ap.add_argument("--frames", type=int, default=120, help="gif frames, log-spaced in step")
    ap.add_argument("--frame-ms", type=int, default=110, help="mean gif frame duration; playback is uniform in log(step), last frame held 2.5 s")
    ap.add_argument("--gif-dpi", type=int, default=72)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    docs = Path(a.docs)
    index = docs_index(docs) if docs.is_dir() else {}
    if a.add_kl:
        for folder in map(Path, a.runs or index.values()):
            if (folder / GIF).exists() and has_kl_strip(yaml.safe_load(open(folder / "config.yaml"))):
                print(f"wrote {add_kl_strip(folder, a.member, a.frames, a.frame_ms, dpi=a.gif_dpi)}", flush=True)
        return
    if not a.grid_only:
        if a.runs:
            runs = []
            for p in map(Path, a.runs):
                runs += [p] if (p / "config.yaml").exists() else sorted(c.parent for c in p.rglob("config.yaml"))
        else:
            runs = runs_from_docs(index, Path(a.runs_root))
            print(f"{len(runs)} exported runs under {a.docs}")
        device = None
        for run in runs:
            try:
                if not (run / "config.yaml").exists():
                    print(f"{run}: not found, skipped")
                    continue
                if not a.plot_only:
                    if (run / SPECTRA).exists() and not a.force:
                        print(f"{run}: already done (--force recomputes)")
                    elif not (run / "checkpoints").is_dir():
                        print(f"{run}: no checkpoints, no spectra" + (" (gif from snapshots only)" if a.gif else ""))
                    else:
                        if torch is None:
                            raise ImportError("computing spectra needs torch (plotting does not)")
                        if device is None:
                            device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                        process_run(run, device, a.layer, a.rows, a.test_frac, a.ridge,
                                    a.geometry_step, a.points, a.quiet, a.vary_configs, a.vary_reps)
                if (run / VARY).exists() and torch is not None:  # exact-belief references for (d)
                    with np.load(run / VARY) as z:
                        missing = "theory_joint_n95" not in z.files
                    if missing:
                        if device is None:
                            device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
                        add_vary_theory(run, device)
                        if not a.quiet:
                            print(f"{run}: added exact-belief vary-one references to {VARY}", flush=True)
                if (run / SPECTRA).exists():
                    print(f"{run}: wrote {plot_run(run, a.member)}", flush=True)
                if a.gif and (run / "snapshots").is_dir():
                    print(f"{run}: wrote {plot_gif(run, a.member, a.frames, a.frame_ms, dpi=a.gif_dpi)}", flush=True)
                if not a.no_export and any((run / f).exists() for f in EXPORTS):
                    export(run, index)
            except Exception as e:  # keep going over the other runs
                print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)
    if docs.is_dir() and not a.no_export:
        path = plot_grid(docs, a.member)
        if path:
            print(f"wrote {path}")
        if a.gif:
            path = plot_grid_gif(docs, a.member, dpi=a.gif_dpi)
            if path:
                print(f"wrote {path}")


if __name__ == "__main__":
    main()
