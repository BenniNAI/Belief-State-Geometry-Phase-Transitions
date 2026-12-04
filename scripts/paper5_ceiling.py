"""How much of the joint belief a factored representation can explain linearly (no training).

    python scripts/paper5_ceiling.py                 # eps 0.5 and 0.02
    python scripts/paper5_ceiling.py 0.5 0.1 0.02

Rebuilds the evaluation set of a paper5_noise run (configs/paper5_noise.yaml, same seed and size;
on a CPU these are different sequences from the GPU runs' but from the same process) and computes, for every context, the exact joint Bayes belief
(243 dims) and the beliefs of the factored filter (the joint belief replaced by the product of its
factor marginals after every token). It then regresses the joint belief on several feature sets,
scored like the model's probes (held-out R^2 pooled over outputs, 50,000 rows, 20% test):
  - the 15 true per-factor marginals
  - the 15 factored-filter beliefs                  (a perfect factored representation)
  - those plus all pairwise products of factors     (factored + pairwise nonlinear features)
  - the full 243-dim product of factored beliefs    (everything a factored model can hold;
                                                     1 - R^2 = entangled share of the variance)
and checks that factored-filter beliefs match the true marginals. Takes ~10 s per eps on a CPU.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.analysis import _r2  # noqa: E402
from bsg.beliefs import TorchProcess, factor_marginals, make_eval_set, make_projection  # noqa: E402
from bsg.config import load_config  # noqa: E402
from bsg.processes import build_process  # noqa: E402


def fit_r2(X: torch.Tensor, Y: torch.Tensor, test_frac: float = 0.2, seed: int = 0) -> float:
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(seed))
    nt = int(test_frac * X.shape[0])
    te, tr = perm[:nt], perm[nt:]
    Xa = torch.cat([torch.ones(X.shape[0], 1, dtype=X.dtype), X], 1)
    W = torch.linalg.lstsq(Xa[tr], Y[tr], rcond=None).solution
    return _r2(Y[te], Xa[te] @ W)


def ceilings(eps: float, config: Path, n_rows: int = 50_000) -> dict:
    cfg = load_config(config, [f"process.noise={eps}"])
    tp = TorchProcess(build_process(cfg["process"]), "cpu")
    st = tp.proc.structure
    dims = st["factor_dims"]
    n_seq, ctx, bos = int(cfg["eval"]["n_sequences"]), int(cfg["data"]["ctx_len"]), bool(cfg["data"]["bos"])
    if not bos:
        raise ValueError("expects a config with a BOS token (inputs at position t have seen t tokens)")
    ev = make_eval_set(tp, n_seq, ctx, bos, seed=cfg["seed"] + 20_000)
    # factored-filter beliefs on the same tokens, aligned with ev.beliefs (belief before token t)
    toks = ev.targets
    proj = make_projection(st, tp.d, tp.eta0, factored=True)
    eta = proj(tp.eta0.expand(n_seq, -1).clone())
    fb = [eta]
    for t in range(ctx - 1):
        eta = proj(tp._step(eta, toks[:, t]))
        fb.append(eta)
    fb = torch.stack(fb, 1).reshape(-1, tp.d)
    Y = ev.beliefs.reshape(-1, tp.d)
    k = sum(dims)
    true_m = ev.probe_targets["factors"].reshape(-1, k)
    fac_m = torch.cat(factor_marginals(fb, dims), -1)
    rows = torch.randperm(Y.shape[0], generator=torch.Generator().manual_seed(1))[:n_rows]
    Y, true_m, fac_m, kron = Y[rows], true_m[rows], fac_m[rows], fb[rows]
    off = [0, *itertools.accumulate(dims)]
    blocks = [fac_m[:, off[i]:off[i + 1]] for i in range(len(dims))]
    pair = torch.cat([(blocks[i][:, :, None] * blocks[j][:, None, :]).flatten(1)
                      for i, j in itertools.combinations(range(len(dims)), 2)], 1)
    return {
        "true marginals": fit_r2(true_m, Y),
        "factored-filter beliefs": fit_r2(fac_m, Y),
        "+ pairwise products": fit_r2(torch.cat([fac_m, pair], 1), Y),
        "full product (243)": fit_r2(kron, Y),
        "filter vs true marginals": fit_r2(fac_m, true_m),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eps", nargs="*", type=float, default=[0.5, 0.02])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "paper5_noise.yaml")
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    for eps in a.eps:
        res = ceilings(eps, a.config)
        print(f"eps {eps}: " + ", ".join(f"{k} {v:.4f}" for k, v in res.items()))


if __name__ == "__main__":
    main()
