"""Add the `projected` reference (exact belief projected onto product states, F2) to finished runs
and redraw their curves.png.

    python scripts/add_projected_ref.py runs                                  # every run below runs/
    python scripts/add_projected_ref.py docs/5-factor/0.02 docs/5-factor/0.5   # single run folders

Runs trained after `projected` became a reference predictor already have it and are only redrawn
(unless --force). For every other run (a folder with config.yaml, reference.json, metrics.csv):

1. Rebuilds the run's evaluation set (same process, size and seed as bsg.train) and adds
   reference.json["projected"] = KL(bayes || projected): the plateau height of a model that holds
   the projected belief. The other references are recomputed too and compared with the stored ones.
   They match only when the eval set is rebuilt on the same kind of device as in training (CUDA vs
   CPU draw different sequences). On a mismatch the stored values are kept, and the entry records
   `same_eval_set: false` and the `factored` value on the rebuilt set, so the two can still be
   compared on the same sequences.
2. If the run has weight checkpoints (checkpoints/step_*.pt), evaluates KL(projected || model) for
   every member at each of them and writes it to metrics.csv (metric kl, target projected),
   replacing earlier rows of this script. Exported folders have no weights: only step 1 applies.
3. Redraws curves.png (bsg.plot.plot_curves).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.analysis import reference_summary  # noqa: E402
from bsg.beliefs import TorchProcess, make_eval_set  # noqa: E402
from bsg.model import EnsembleTransformer, ModelConfig  # noqa: E402
from bsg.processes import build_process  # noqa: E402

REF = "projected"


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-10 + 1e-6 * abs(b)


@torch.no_grad()
def kl_to_model(model, ev, chunk: int = 256) -> list[float]:
    """KL(projected || model) per member, averaged over sequences and positions."""
    n, L = ev.inputs.shape
    tot = torch.zeros(model.E, dtype=torch.float64, device=ev.inputs.device)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        logp = torch.log_softmax(model(ev.inputs[a:b].unsqueeze(0).expand(model.E, -1, -1)).double(), -1)
        p = ev.refs[REF][a:b].unsqueeze(0)
        tot += (torch.xlogy(p, p) - p * logp).sum(-1).sum((1, 2))
    return (tot / (n * L)).tolist()


def process_run(run: Path, device: torch.device, force: bool = False) -> str:
    from bsg.plot import plot_curves  # matplotlib only when needed

    cfg = yaml.safe_load(open(run / "config.yaml"))
    stored = json.load(open(run / "reference.json"))
    if REF in stored and not stored[REF].get("added_by") and not force:
        plot_curves(run)
        return "already had it from training; redrawn"

    proc = build_process(cfg["process"])
    if not (run / "process.json").exists():  # older exports lack it; bsg.plot needs it
        with open(run / "process.json", "w") as f:
            json.dump({"name": proc.name, "vocab_size": proc.vocab_size, "n_states": proc.n_states,
                       "structure": proc.structure}, f, indent=1)
    tp = TorchProcess(proc, device)
    dc, ec, tc = cfg["data"], cfg["eval"], cfg["train"]
    bos, ctx = bool(dc["bos"]), int(dc["ctx_len"])
    ev = make_eval_set(tp, int(ec["n_sequences"]), ctx, bos, seed=cfg["seed"] + 20_000)
    if REF not in ev.refs:
        return "no product structure: nothing to add"
    new = reference_summary(ev)
    same = all(_close(new[k]["mean"], v["mean"]) for k, v in stored.items()
               if k in new and k != REF and not k.startswith("_"))
    entry = {**new[REF], "added_by": "scripts/add_projected_ref.py", "same_eval_set": same}
    if not same and "factored" in new:
        entry["factored_on_this_set"] = new["factored"]["mean"]
    stored[REF] = entry
    with open(run / "reference.json", "w") as f:
        json.dump(stored, f, indent=1)
    msg = (f"plateau KL(bayes||projected) = {entry['mean']:.3e}"
           f" (factored {stored['factored']['mean']:.3e}{'' if same else ', rebuilt eval set differs'})")

    cks = sorted((run / "checkpoints").glob("step_*.pt")) if (run / "checkpoints").is_dir() else []
    if cks:
        torch.set_float32_matmul_precision("highest")
        model = EnsembleTransformer(ModelConfig(**cfg["model"]), tp.V + int(bos), tp.V, ctx,
                                    int(tc["n_seeds"]), seed=cfg["seed"]).to(device).eval()
        new_rows = []
        for ck in cks:
            state = torch.load(ck, map_location=device)
            model.load_state_dict(state["model"])
            for e, v in enumerate(kl_to_model(model, ev)):
                new_rows.append({"step": int(state["step"]), "member": e, "metric": "kl", "layer": "",
                                 "target": REF, "value": v})
        with open(run / "metrics.csv", newline="") as f:
            r = csv.DictReader(f)
            fields = r.fieldnames
            rows = [x for x in r if not (x["metric"] == "kl" and x["target"] == REF)]
        with open(run / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
            w.writerows(new_rows)
        msg += f"; KL(projected||model) at {len(cks)} weight checkpoints"
    else:
        msg += "; no weights, so no KL(projected||model) curve"
    plot_curves(run)
    return msg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (folders without reference.json are skipped)")
    ap.add_argument("--device", default=None, help="default: cuda if available (as in training)")
    ap.add_argument("--force", action="store_true", help="recompute even if the run already has `projected`")
    a = ap.parse_args(argv)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    runs = []
    for p in map(Path, a.runs):  # a folder that is not a run is searched for runs
        runs += [p] if (p / "reference.json").exists() else sorted(r.parent for r in p.rglob("reference.json"))
    for run in runs:
        if not (run / "metrics.csv").exists() or not (run / "config.yaml").exists():
            continue
        try:
            print(f"{run}: {process_run(run, device, a.force)}", flush=True)
        except Exception as e:  # keep going over the other runs
            print(f"{run}: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
