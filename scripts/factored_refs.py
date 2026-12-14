"""Gap between the exact (joint) predictor and three "factored" predictors, vs channel noise.

    python scripts/factored_refs.py                                  # sharp setting, theory_sharp grid
    python scripts/factored_refs.py --factor-params 0.15 0.6 --tag paper

For a product process behind the Eq. 33 channel, on the same noisy sequences (aligned like the
eval set), with J the exact Bayes belief:
  F2     product of the per-factor marginals of J at every position (projection of the exact
         belief; the probe targets `factor{f}` are these marginals)
  ADF    the `factored` reference / bsg.theory dL_tok: filter that applies the noisy update to
         the product belief and projects onto its marginals after every token
  F1     each factor updated with its own sub-token using the noise-free operators (ignores
         corruption); prediction passed through the channel
All predictions are next-token distributions under the noisy process. Reported per eps:
E[KL(p_J || p_ref)] in nats/token with standard errors over sequences, plus E[KL(p_F2 || p_ADF)].

Output: docs/noise_scaling/theory/factored_refs_<tag>.csv (and _per_position.csv).
"""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.beliefs import TorchProcess, align, make_projection, n_tokens_for  # noqa: E402
from bsg.config import load_config  # noqa: E402
from bsg.processes import build_process  # noqa: E402
from bsg.theory import _normalise, kl_stable, read_csv, set_factor_params  # noqa: E402

REFS = ("F2", "ADF", "F1")


@torch.no_grad()
def predictions(tp: TorchProcess, tp_clean: TorchProcess, tokens: torch.Tensor, bos: bool) -> dict:
    st = tp.proc.structure
    proj = make_projection(st, tp.d, tp.eta0, factored=True)
    beliefs = tp.filter(tokens)  # (n, L+1, d) exact J
    n, L1, d = beliefs.shape
    out = {
        "J": _normalise(tp.predict(beliefs)),
        "F2": _normalise(tp.predict(proj(beliefs.reshape(-1, d)).reshape(n, L1, d))),
        "ADF": _normalise(tp.projected_filter(tokens, proj)),
        # noise-free product operators keep a product belief a product: this is the per-factor update
        "F1": _normalise(tp.predict(tp_clean.filter(tokens))),
    }
    _, _, sl = align(tokens, bos, tp.V)
    return {k: v[:, sl] for k, v in out.items()}


def run(spec: dict, eps: float, ctx: int, bos: bool, n_seq: int, chunk: int, seed: int, device: str):
    s = copy.deepcopy(spec)
    s["noise"] = float(eps)
    tp = TorchProcess(build_process(s), device)
    clean = copy.deepcopy(spec)
    clean["noise"] = 0.0
    tp_clean = TorchProcess(build_process(clean), device)
    assert tp_clean.d == tp.d and tp_clean.V == tp.V
    g = torch.Generator(device=tp.device).manual_seed(seed)
    n_tok = n_tokens_for(ctx, bos)
    names = [*REFS, "F2_vs_ADF"]
    per_seq = {k: [] for k in names}  # per-sequence mean over positions
    per_pos = {k: torch.zeros(ctx, dtype=torch.float64) for k in names}
    done = 0
    while done < n_seq:
        c = min(chunk, n_seq - done)
        p = predictions(tp, tp_clean, tp.sample(c, n_tok, generator=g), bos)
        kls = {r: kl_stable(p["J"], p[r]) for r in REFS}
        kls["F2_vs_ADF"] = kl_stable(p["F2"], p["ADF"])
        for k, v in kls.items():  # v: (c, ctx)
            per_seq[k].append(v.mean(1).cpu())
            per_pos[k] += v.sum(0).cpu()
        done += c
    row = {"eps": eps, "n_seq": n_seq}
    for k in names:
        v = torch.cat(per_seq[k])
        row[f"kl_J_{k}" if k in REFS else "kl_F2_ADF"] = float(v.mean())
        row[(f"kl_J_{k}" if k in REFS else "kl_F2_ADF") + "_se"] = float(v.std() / np.sqrt(len(v)))
    row["ADF_over_F2"] = row["kl_J_ADF"] / row["kl_J_F2"] if row["kl_J_F2"] > 0 else float("nan")
    pos = [{"eps": eps, "position": t, **{f"kl_J_{k}": float(per_pos[k][t] / n_seq) for k in REFS}}
           for t in range(ctx)]
    return row, pos


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "noise_scaling.yaml"))
    ap.add_argument("--factor-params", nargs=2, type=float, metavar=("X", "ALPHA"))
    ap.add_argument("--eps", nargs="+", type=float, help="default: the eps of docs/noise_scaling/theory/theory_<tag>.csv")
    ap.add_argument("--tag", default="sharp")
    ap.add_argument("--n-seq", type=int, default=200_000)
    ap.add_argument("--chunk", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, [])
    spec = cfg["process"]
    if a.factor_params:
        spec = set_factor_params(spec, *a.factor_params)
    ctx, bos = int(cfg["data"]["ctx_len"]), bool(cfg["data"]["bos"])
    eps = a.eps or [r["eps"] for r in read_csv(ROOT / "docs" / "noise_scaling" / "theory" / f"theory_{a.tag}.csv")]
    rows, pos = [], []
    print(f"{'eps':>8} {'J||F2':>10} {'J||ADF':>10} {'J||F1':>10} {'ADF/F2':>7} {'F2||ADF':>10}", flush=True)
    for e in sorted(eps):
        r, p = run(spec, e, ctx, bos, a.n_seq, a.chunk, a.seed, a.device)
        rows.append(r)
        pos += p
        print(f"{e:8.4g} {r['kl_J_F2']:10.3e} {r['kl_J_ADF']:10.3e} {r['kl_J_F1']:10.3e} "
              f"{r['ADF_over_F2']:7.2f} {r['kl_F2_ADF']:10.3e}", flush=True)
    out = ROOT / "docs" / "noise_scaling" / "theory" / f"factored_refs_{a.tag}.csv"
    write_csv(out, rows)
    write_csv(out.with_name(out.stem + "_per_position.csv"), pos)
    print(out)


if __name__ == "__main__":
    main()
