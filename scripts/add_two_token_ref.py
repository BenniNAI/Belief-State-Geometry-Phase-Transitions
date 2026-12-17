"""Add the `two_token` reference predictor to finished runs: P(x_{t+1} | x_{t-1}, x_t), the Bayes
prediction from the last two tokens only (the stationary belief updated on them). Its plateau height
KL(bayes || two_token) is drawn into the loss panel next to `last_token`.

    python scripts/add_two_token_ref.py docs/5-factor/escape/1M+2B

For each run folder (config.yaml, reference.json, metrics.csv):
1. Rebuilds the run's evaluation set (same process, size and seed as bsg.train) and adds
   reference.json["two_token"]: mean and per position. At the first input position it equals
   `last_token` (only one token seen), and after BOS it equals `unigram`.
   The rebuilt set matches the training one only on the same kind of device (CUDA vs CPU draw
   different sequences). The entry records `same_eval_set` (whether the recomputed `last_token`
   matches the stored one) and `last_token_on_this_set`, so the two can be compared on the same
   sequences.
2. Redraws curves.png. Redraw the grid with `python -m bsg.grid loss docs/<study>`.
No KL(two_token || model) curve: that needs the weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.analysis import reference_summary  # noqa: E402
from bsg.beliefs import TorchProcess, align, n_tokens_for, reference_predictors  # noqa: E402
from bsg.processes import build_process  # noqa: E402

REF = "two_token"


@torch.no_grad()
def two_token_predictor(tp: TorchProcess, tokens: torch.Tensor) -> torch.Tensor:
    """(n, L+1, V): index t+1 predicts the token after tokens[:, t] from tokens[:, t-1:t+1] only."""
    n, L = tokens.shape
    uni = tp.predict(tp.eta0)
    out = uni.expand(n, L + 1, -1).clone()
    eta = tp.eta0.expand(n, -1)
    one = None
    for t in range(L):
        cur = tp._step(eta, tokens[:, t])  # last token only
        two = cur if one is None else tp._step(one, tokens[:, t])
        out[:, t + 1] = tp.predict(two)
        one = cur
    out = out.clamp_min(0)
    return out / out.sum(-1, keepdim=True)


@torch.no_grad()
def process_run(run: Path, device: torch.device) -> str:
    from bsg.plot import plot_curves  # matplotlib only when needed

    cfg = yaml.safe_load(open(run / "config.yaml"))
    stored = json.load(open(run / "reference.json"))
    tp = TorchProcess(build_process(cfg["process"]), device)
    dc, ec = cfg["data"], cfg["eval"]
    bos, ctx = bool(dc["bos"]), int(dc["ctx_len"])
    # as bsg.beliefs.make_eval_set, keeping the raw tokens for the two-token predictor
    g = torch.Generator(device=device).manual_seed(cfg["seed"] + 20_000)
    tokens = tp.sample(int(ec["n_sequences"]), n_tokens_for(ctx, bos), generator=g)
    refs = reference_predictors(tp, tokens, tp.filter(tokens))
    refs[REF] = two_token_predictor(tp, tokens)
    _, _, sl = align(tokens, bos, tp.V)

    class _Ev:  # what reference_summary reads
        pass
    ev = _Ev()
    ev.refs = {k: refs[k][:, sl] for k in ("bayes", "last_token", REF)}
    new = reference_summary(ev)
    lt_new, lt_old = new["last_token"]["mean"], stored["last_token"]["mean"]
    same = abs(lt_new - lt_old) <= 1e-10 + 1e-6 * abs(lt_old)
    stored[REF] = {**new[REF], "added_by": "scripts/add_two_token_ref.py", "same_eval_set": same,
                   "last_token_on_this_set": lt_new}
    with open(run / "reference.json", "w") as f:
        json.dump(stored, f, indent=1)
    plot_curves(run)
    return (f"KL(bayes||two_token) = {new[REF]['mean']:.3e}, KL(bayes||last_token) = {lt_old:.3e}"
            f" (on this set {lt_new:.3e}{'' if same else ', rebuilt eval set differs'})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders, e.g. docs/5-factor/escape/1M+2B")
    ap.add_argument("--device", default=None, help="default: cuda if available (as in training)")
    a = ap.parse_args(argv)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for run in map(Path, a.runs):
        print(f"{run}: {process_run(run, device)}", flush=True)


if __name__ == "__main__":
    main()
