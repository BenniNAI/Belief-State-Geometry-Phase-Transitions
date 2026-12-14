"""Exact (Monte Carlo) quantities at the factored plateau, as a function of channel noise.

    python -m bsg.theory configs/noise_scaling.yaml --eps-grid 1e-3 0.5 15 \
        --out docs/noise_scaling/theory/theory_sharp.csv
    python -m bsg.theory configs/noise_scaling.yaml --factor-params 0.15 0.6 --eps-grid 1e-3 0.5 15 \
        --target-rse 0.02 --out docs/noise_scaling/theory/theory_paper.csv

For a process spec (taken from a config, with `--set` overrides), context length and BOS
setting, with p_bayes the Bayes-optimal next-token distribution and p_fac the `factored`
reference predictor (mean-field filter, `make_projection(..., factored=True)`), all averaged
over contexts c and input positions t (same alignment as the eval set, see `beliefs.align`):

    dL_tok    E[KL(p_bayes || p_fac)]  (nats/token), with standard error over sequences;
              equals reference.json["factored"]["mean"] on the same sequences
    dL_seq    dL_tok * ctx_len
    C         E[delta delta^T], delta = p_bayes - p_fac  (V x V gradient-signal matrix)
              eigenvalues s_k^2, s_1 = sqrt(largest), participation ratio, modes for 95% trace
    C_chi     E[(delta/sqrt p_bayes)(delta/sqrt p_bayes)^T]; trace(C_chi) -> 2 dL_tok as eps -> 0

All theory computations are float64. Sequences are processed in chunks drawn from one
generator with the same seed for every eps (common random numbers), so curves against eps are
smooth. With --target-rse, the number of sequences is first chosen so that the relative
standard error of dL_tok at the smallest eps is below the target, then used for every eps.

Outputs: <out>.csv (one row per eps), <out>_per_position.csv, <out>.png.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
from pathlib import Path

import numpy as np
import torch

from .beliefs import TorchProcess, align, make_projection, n_tokens_for
from .config import load_config, set_dotted
from .processes import build_process

N_EIG = 8  # leading eigenvalues written to the CSV
TOP_CLUSTER = 0.75  # eigenvalues >= this fraction of the largest form the leading cluster


def _normalise(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp_min(0)
    return p / p.sum(-1, keepdim=True)


def kl_stable(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) over the last axis, accurate when q is close to p:
    sum_x p log(p/q) = -sum_x p log1p((q - p)/p), with 0 log 0 = 0."""
    pos = p > 0
    r = torch.where(pos, (q - p) / torch.where(pos, p, torch.ones_like(p)), torch.zeros_like(p))
    return -(p * torch.log1p(r.clamp_min(-1 + 1e-300))).sum(-1)


@torch.no_grad()
def plateau_terms(tp: TorchProcess, tokens: torch.Tensor, bos: bool):
    """p_bayes and p_fac (n, ctx, V) aligned to model input positions, float64.
    Normalised exactly as in `beliefs.reference_predictors`."""
    st = tp.proc.structure
    beliefs = tp.filter(tokens)
    pb = _normalise(tp.predict(beliefs))
    pf = _normalise(tp.projected_filter(tokens, make_projection(st, tp.d, tp.eta0, factored=True)))
    _, _, sl = align(tokens, bos, tp.V)
    return pb[:, sl], pf[:, sl]


class _Acc:
    """Running sums over sequences (float64)."""

    def __init__(self, L: int, V: int, dev):
        f = dict(dtype=torch.float64, device=dev)
        self.n = 0
        self.kl_seq_sum = 0.0  # sum over sequences of per-sequence mean KL
        self.kl_seq_sq = 0.0
        self.kl_pos = torch.zeros(L, **f)
        self.C_pos = torch.zeros(L, V, V, **f)
        self.Cchi_pos = torch.zeros(L, V, V, **f)
        self.chunk_C = []  # per-chunk (n_chunk, C sum) for jackknife errors

    def add(self, pb, pf):
        n = pb.shape[0]
        kl = kl_stable(pb, pf)  # (n, L)
        ks = kl.mean(1)
        self.n += n
        self.kl_seq_sum += float(ks.sum())
        self.kl_seq_sq += float((ks * ks).sum())
        self.kl_pos += kl.sum(0)
        d = pb - pf
        Cs = torch.einsum("nli,nlj->lij", d, d)
        self.C_pos += Cs
        chi = torch.where(pb > 0, d / pb.clamp_min(1e-300).sqrt(), torch.zeros_like(d))
        self.Cchi_pos += torch.einsum("nli,nlj->lij", chi, chi)
        self.chunk_C.append((n, Cs.sum(0)))

    @property
    def mean(self):
        return self.kl_seq_sum / max(1, self.n)

    @property
    def se(self):
        if self.n < 2:
            return float("nan")
        m = self.mean
        var = max(0.0, self.kl_seq_sq / self.n - m * m) * self.n / (self.n - 1)
        return math.sqrt(var / self.n)


def spectrum(C: torch.Tensor) -> dict:
    """Eigen-summary of a symmetric PSD matrix (float64)."""
    ev = torch.linalg.eigvalsh(C).flip(0).clamp_min(0).cpu().numpy()
    tr = float(ev.sum())
    out = {"trace": tr, "eig": ev, "s1": float(math.sqrt(ev[0])) if len(ev) else 0.0}
    if tr > 0:
        out["pr"] = tr ** 2 / float((ev ** 2).sum())
        out["n_modes95"] = int(np.searchsorted(np.cumsum(ev) / tr, 0.95 - 1e-12) + 1)
    else:
        out["pr"], out["n_modes95"] = 0.0, 0
    return out


def interaction_projectors(factor_vocab) -> dict[int, torch.Tensor]:
    """Orthogonal projectors on joint-token space, split by interaction order: order k is
    spanned by products of k non-constant per-factor directions and constant directions for the
    rest (order 0 = all-ones). Joint token = z_1 + V_1 z_2 + ..., so factor 1 is the fastest
    index. For three 3-token factors the dimensions are 1, 6, 12, 8."""
    bases = []
    for v in factor_vocab:
        u0 = torch.full((v, 1), 1 / math.sqrt(v), dtype=torch.float64)
        q, _ = torch.linalg.qr(torch.cat([u0, torch.eye(v, dtype=torch.float64)[:, :v - 1]], 1))
        bases.append((u0, q[:, 1:].contiguous()))
    out = {}
    nf = len(factor_vocab)
    for mask in range(2 ** nf):
        M = torch.ones(1, 1, dtype=torch.float64)
        for f in range(nf):  # later factors are slower indices
            M = torch.kron(bases[f][(mask >> f) & 1], M)
        k = bin(mask).count("1")
        out[k] = out.get(k, 0) + M @ M.T
    return out


def order_fractions(C: torch.Tensor, projectors) -> dict[int, float]:
    tr = float(C.trace())
    return {k: float((P @ C).trace()) / tr if tr > 0 else float("nan") for k, P in projectors.items()}


@torch.no_grad()
def compute(spec: dict, ctx_len: int, bos: bool, n_seq: int, chunk: int = 20_000, seed: int = 0,
            device="cpu", target_rse: float | None = None, max_seq: int | None = None) -> dict:
    """Plateau quantities for one process spec. With target_rse, keeps adding chunks (beyond
    n_seq) until the relative standard error of dL_tok is below target_rse or max_seq is hit."""
    tp = TorchProcess(build_process(spec), device)
    if tp.proc.structure.get("type") != "product":
        raise ValueError("bsg.theory needs a `product` process")
    g = torch.Generator(device=tp.device).manual_seed(seed)
    n_tok = n_tokens_for(ctx_len, bos)
    acc = _Acc(ctx_len, tp.V, tp.device)
    max_seq = max_seq or n_seq
    while True:
        need = n_seq - acc.n
        if need <= 0:
            if target_rse is None or acc.n >= max_seq:
                break
            if acc.mean > 0 and acc.se / acc.mean < target_rse:
                break
            if acc.mean == 0:
                break
            need = min(chunk, max_seq - acc.n)
        c = min(chunk, need)
        tokens = tp.sample(c, n_tok, generator=g)
        acc.add(*plateau_terms(tp, tokens, bos))
    return summarise(acc, ctx_len, tp.proc.structure.get("factor_vocab"))


def summarise(acc: _Acc, ctx_len: int, factor_vocab=None) -> dict:
    n = acc.n
    C = acc.C_pos.sum(0) / (n * ctx_len)
    Cchi = acc.Cchi_pos.sum(0) / (n * ctx_len)
    sp, spc = spectrum(C), spectrum(Cchi)
    dL = acc.mean
    # jackknife standard error of s_1 over chunks
    s1_se = float("nan")
    if len(acc.chunk_C) >= 3:
        tot = sum(Cs for _, Cs in acc.chunk_C)
        loo = []
        for k, Cs in acc.chunk_C:
            loo.append(spectrum((tot - Cs) / ((n - k) * ctx_len))["s1"])
        loo = np.array(loo)
        m = len(loo)
        s1_se = float(math.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum()))
    row = {
        "n_seq": n, "dL_tok": dL, "dL_tok_se": acc.se, "dL_seq": dL * ctx_len,
        "s1": sp["s1"], "s1_se": s1_se, "s1sq_over_dL": sp["s1"] ** 2 / dL if dL > 0 else float("nan"),
        "trace_C": sp["trace"], "pr": sp["pr"], "n_modes95": sp["n_modes95"],
        "trace_Cchi": spc["trace"], "Cchi_over_2dL": spc["trace"] / (2 * dL) if dL > 0 else float("nan"),
        "s1_chi": spc["s1"], "pr_chi": spc["pr"], "n_modes95_chi": spc["n_modes95"],
    }
    # The leading eigenvalues come in near-degenerate clusters (factor-permutation symmetry), so
    # the sampled top eigenvalue is biased up by noise; the cluster mean is a robust s_1.
    ev = sp["eig"]
    top = ev[ev >= TOP_CLUSTER * ev[0]] if ev[0] > 0 else ev[:1]
    row["n_top"] = int(len(top))
    row["s1_top"] = float(math.sqrt(top.mean()))
    if factor_vocab:
        for k, fr in sorted(order_fractions(C, interaction_projectors(factor_vocab)).items()):
            if k > 0:
                row[f"frac_order{k}"] = fr
    for k in range(N_EIG):
        row[f"eig{k + 1}"] = float(sp["eig"][k]) if k < len(sp["eig"]) else 0.0
    per_pos = []
    for t in range(ctx_len):
        spt = spectrum(acc.C_pos[t] / n)
        sct = spectrum(acc.Cchi_pos[t] / n)
        per_pos.append({"position": t, "dL": float(acc.kl_pos[t] / n), "s1": spt["s1"], "pr": spt["pr"],
                        "n_modes95": spt["n_modes95"], "trace_Cchi": sct["trace"]})
    return {"row": row, "per_position": per_pos, "C": C, "C_chi": Cchi}


def local_slopes(x, y):
    """d ln y / d ln x by central differences on a log grid (one-sided at the ends)."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(lx) < 2:
        return np.full(len(lx), np.nan)
    return np.gradient(ly, lx)


def set_factor_params(spec: dict, x: float, alpha: float) -> dict:
    spec = copy.deepcopy(spec)
    for f in spec["factors"]:
        if f.get("type") != "mess3":
            raise ValueError("--factor-params applies to mess3 factors only")
        f["x"], f["alpha"] = float(x), float(alpha)
    return spec


def run_grid(spec: dict, eps_values, ctx_len: int, bos: bool, eps_key: str = "noise", n_seq: int = 200_000,
             chunk: int = 20_000, seed: int = 0, device="cpu", target_rse=None, max_seq=None, quiet=False):
    eps_values = sorted(float(e) for e in eps_values)
    if target_rse is not None:
        s = copy.deepcopy(spec)
        set_dotted(s, eps_key, min(e for e in eps_values if e > 0))
        probe = compute(s, ctx_len, bos, n_seq, chunk, seed, device, target_rse, max_seq)
        n_seq = probe["row"]["n_seq"]
        if not quiet:
            r = probe["row"]
            print(f"n_seq = {n_seq:,} (relative SE {r['dL_tok_se'] / r['dL_tok']:.2%} at smallest eps)")
    rows, per_pos = [], []
    for e in eps_values:
        s = copy.deepcopy(spec)
        set_dotted(s, eps_key, e)
        res = compute(s, ctx_len, bos, n_seq, chunk, seed, device)
        r = {"eps": e, **res["row"]}
        rows.append(r)
        per_pos += [{"eps": e, **p} for p in res["per_position"]]
        if not quiet:
            print(f"eps {e:.4g}: dL_tok {r['dL_tok']:.4e} +- {r['dL_tok_se']:.1e}  s1 {r['s1']:.4e}  "
                  f"s1^2/dL {r['s1sq_over_dL']:.4f}  modes95 {r['n_modes95']}  "
                  f"tr(Cchi)/2dL {r['Cchi_over_2dL']:.4f}", flush=True)
    pos = [r for r in rows if r["dL_tok"] > 0]
    sl_dl = local_slopes([r["eps"] for r in pos], [r["dL_tok"] for r in pos])
    sl_s1 = local_slopes([r["eps"] for r in pos], [r["s1"] for r in pos])
    for r in rows:
        r["slope_dL"] = r["slope_s1"] = float("nan")
    for r, a, b in zip(pos, sl_dl, sl_s1):
        r["slope_dL"], r["slope_s1"] = float(a), float(b)
    return rows, per_pos


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path) -> list[dict]:
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def plot(rows, path: Path, title: str = ""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["eps"] > 0 and r["dL_tok"] > 0]
    e = np.array([r["eps"] for r in rows])
    g = lambda k: np.array([r[k] for r in rows])
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    ax = axs[0, 0]
    ax.errorbar(e, g("dL_tok"), yerr=2 * g("dL_tok_se"), fmt="o-", ms=3, color="#2f6db5")
    ref = g("dL_tok")[0] * (e / e[0]) ** 2
    ax.plot(e, ref, ":", color="#888", label="∝ eps²")
    ax.set(xscale="log", yscale="log", xlabel="eps", ylabel="ΔL_tok [nats/token]", title="loss gap")
    ax.legend(fontsize=8)
    ax = axs[0, 1]
    ax.errorbar(e, g("s1"), yerr=2 * np.nan_to_num(g("s1_se")), fmt="o-", ms=3, color="#d1495b")
    ax.plot(e, g("s1")[0] * (e / e[0]), ":", color="#888", label="∝ eps")
    ax.set(xscale="log", yscale="log", xlabel="eps", ylabel="s_1", title="top gradient-signal mode")
    ax.legend(fontsize=8)
    ax = axs[0, 2]
    r1, r2 = g("s1sq_over_dL"), g("trace_C") / g("dL_tok")
    ax.plot(e, r1 / r1[0], "o-", ms=3, color="#444", label=f"s_1² / ΔL_tok  (÷ {r1[0]:.3g})")
    ax.plot(e, r2 / r2[0], "s--", ms=3, color="#999", label=f"tr C / ΔL_tok  (÷ {r2[0]:.3g})")
    ax.set(xscale="log", xlabel="eps", ylabel="relative to smallest eps", title="s_1² ∝ ΔL ?")
    ax.legend(fontsize=8)
    ax = axs[1, 0]
    ax.plot(e, g("n_top"), "D-", ms=3, label=f"leading cluster (eig >= {TOP_CLUSTER} x largest)")
    ax.plot(e, g("n_modes95"), "o-", ms=3, label="modes for 95% tr C")
    ax.plot(e, g("pr"), "s--", ms=3, label="participation ratio (C)")
    ax.plot(e, g("n_modes95_chi"), "^-", ms=3, label="modes for 95% tr C_chi")
    ax.plot(e, g("pr_chi"), "v--", ms=3, label="participation ratio (C_chi)")
    ax.set(xscale="log", xlabel="eps", ylabel="number of modes", title="escape modes")
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    ax.plot(e, g("slope_dL"), "o-", ms=3, label="d ln ΔL / d ln eps")
    ax.plot(e, g("slope_s1"), "s-", ms=3, label="d ln s_1 / d ln eps")
    ax.axhline(2, color="#2f6db5", ls=":", lw=1)
    ax.axhline(1, color="#d1495b", ls=":", lw=1)
    ax.set(xscale="log", xlabel="eps", ylabel="local log-log slope", title="local exponents")
    ax.legend(fontsize=8)
    ax = axs[1, 2]
    ax.plot(e, g("Cchi_over_2dL"), "o-", ms=3, color="#444")
    ax.axhline(1, color="#888", ls=":")
    ax.set(xscale="log", xlabel="eps", ylabel="tr C_chi / (2 ΔL_tok)", title="Fisher check")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="config whose process / data.ctx_len / data.bos are used")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="dotted config overrides (may be repeated)")
    ap.add_argument("--factor-params", nargs=2, type=float, metavar=("X", "ALPHA"),
                    help="set x and alpha of every mess3 factor")
    ap.add_argument("--eps-key", default="noise", help="key inside the process spec to vary")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--eps", nargs="+", type=float)
    g.add_argument("--eps-grid", nargs=3, type=float, metavar=("MIN", "MAX", "N"), help="log-spaced grid")
    ap.add_argument("--n-seq", type=int, default=200_000, help="sequences per eps (minimum with --target-rse)")
    ap.add_argument("--target-rse", type=float, default=None,
                    help="choose n so the relative SE of dL_tok at the smallest eps is below this")
    ap.add_argument("--max-seq", type=int, default=20_000_000)
    ap.add_argument("--chunk", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="output CSV path")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    spec = cfg["process"]
    if a.factor_params:
        spec = set_factor_params(spec, *a.factor_params)
    ctx, bos = int(cfg["data"]["ctx_len"]), bool(cfg["data"]["bos"])
    eps = a.eps if a.eps else np.logspace(np.log10(a.eps_grid[0]), np.log10(a.eps_grid[1]), int(a.eps_grid[2]))
    rows, per_pos = run_grid(spec, eps, ctx, bos, a.eps_key, a.n_seq, a.chunk, a.seed, a.device,
                             a.target_rse, a.max_seq)
    out = Path(a.out)
    write_csv(out, rows)
    write_csv(out.with_name(out.stem + "_per_position.csv"), per_pos)
    fac = spec["factors"][0]
    plot(rows, out.with_suffix(".png"),
         f"{len(spec['factors'])} x {fac.get('type')} (x={fac.get('x')}, alpha={fac.get('alpha')}), "
         f"ctx {ctx}, bos {bos}, n_seq {rows[0]['n_seq']:,}")
    print(out)


if __name__ == "__main__":
    main()
