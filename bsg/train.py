"""Train an ensemble of small transformers on a generating process and record order
parameters at log-spaced checkpoints.

    python -m bsg.train configs/mess3_replication.yaml
    python -m bsg.train configs/factored_noise.yaml --set process.noise=0.05 train.steps=2000

Outputs (in runs/<name>/):
    config.yaml        resolved config
    process.json       process name, sizes, structure;  process_T.npy  transition matrices
                       (large products: process_factors_T.npz, the factors' matrices instead)
    reference.json     KL(bayes || ref) of each reference predictor (predicted plateau heights)
    metrics.csv        long format: step, member, metric, layer, target, value
    train_log.csv      training loss per member every `log_every` steps
    per_position.npz   per-position loss and KL curves at every checkpoint
    unigram_stage.npz  (if eval.unigram_stage) context-averaged log-probabilities and the number
                       of times each token was seen in training, at every checkpoint
    extras.json        (if eval.extras) the exact side of the extra order parameters (bsg.extras)
    snapshots/         probe predictions on held-out points, for geometry plots
    checkpoints/       ensemble weights (if eval.save_weights)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .analysis import evaluate, reference_summary
from .extras import Extras
from .beliefs import DataStream, TorchProcess, make_eval_set
from .config import checkpoint_steps, load_config
from .model import EnsembleTransformer, ModelConfig, count_params, make_optimizer, per_member_loss
from .processes import build_process

METRIC_FIELDS = ["step", "member", "metric", "layer", "target", "value"]


def _device(cfg):
    if cfg.get("device"):
        return torch.device(cfg["device"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def weight_checkpoint_steps(ckpts: list[int], total: int, per_decade=None) -> set[int]:
    """Checkpoints at which weights are saved. per_decade=None: all of them (default).
    Otherwise a sparse log-spaced subset: `per_decade` targets per decade, each snapped to the
    nearest evaluation checkpoint (in log step), plus step 0 and the final step."""
    if per_decade is None:
        return set(ckpts)
    out = {0, total} & set(ckpts) | {total}
    pos = np.array([c for c in ckpts if c > 0], dtype=float)
    if per_decade and len(pos) and total > 1:
        k = int(np.ceil(float(per_decade) * np.log10(total))) + 1
        for t in np.logspace(0, np.log10(total), k):
            out.add(int(pos[np.argmin(np.abs(np.log(pos) - np.log(t)))]))
    return out


def stop_target(step: int, excess: list[float], gap: float, total: int, rule: dict | None,
                phi: list[float] | None = None):
    """Early stop after the escape from a plateau (train.stop_after_exit). Returns the step at
    which to end training, or None to continue. Once every member has escaped, training continues
    for `margin` x the steps so far (so the transition is fully recorded) and then stops; never
    beyond `total`. Step 0 never triggers. Escaped means
      on: excess (default)  every member's excess loss is below frac * gap (frac 0.5 = half the
                            gap recovered). A model at the factored predictor has excess = 1 x gap,
                            so frac >= 1 can fire on the plateau itself.
      on: phi               every member's fraction towards Bayes along the step from `factored`
                            (eval.extras fisher_split, target phi) is at least `level` (default
                            0.5), and its excess loss below `within` x gap (default 10, so that the
                            arbitrary projection of an untrained model cannot fire it)."""
    if not rule or step <= 0 or not (gap > 0) or not excess:
        return None
    margin = float(rule.get("margin", 0.5))
    if rule.get("on", "excess") == "phi":
        escaped = bool(phi) and min(phi) >= float(rule.get("level", 0.5)) \
            and max(excess) < float(rule.get("within", 10.0)) * gap
    else:
        escaped = max(excess) < float(rule.get("frac", 0.5)) * gap
    if escaped:
        return min(total, max(step + 1, int(math.ceil(step * (1 + margin)))))
    return None


def stop_reason(rule: dict) -> str:
    if rule.get("on", "excess") == "phi":
        return f"all members at phi >= {rule.get('level', 0.5)}"
    return f"all members below {rule.get('frac', 0.5)} x gap"


def run(cfg: dict, out_dir: str | Path | None = None, quiet: bool = False) -> Path:
    out = Path(out_dir) if out_dir else Path(cfg["out_dir"]) / cfg["name"]
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    dev = _device(cfg)
    torch.manual_seed(cfg["seed"])
    proc = build_process(cfg["process"])
    tp = TorchProcess(proc, dev)
    dc, mc, tc, ec = cfg["data"], cfg["model"], cfg["train"], cfg["eval"]
    bos, ctx, E, B = bool(dc["bos"]), int(dc["ctx_len"]), int(tc["n_seeds"]), int(dc["batch_size"])
    accum = int(tc.get("grad_accum") or 1)
    if B % accum:
        raise ValueError(f"data.batch_size ({B}) must be divisible by train.grad_accum ({accum})")

    with open(out / "process.json", "w") as f:
        json.dump({"name": proc.name, "vocab_size": tp.V, "n_states": tp.d,
                   "structure": proc.structure}, f, indent=1)
    if proc.T.size <= 10_000_000 or not proc.factors:
        np.save(out / "process_T.npy", proc.T)
    else:  # e.g. 5-factor paper process: joint T is 200 MB; save the factors (+ noise in process.json)
        np.savez(out / "process_factors_T.npz", *[f.T for f in proc.factors])

    model = EnsembleTransformer(ModelConfig(**mc), tp.V + int(bos), tp.V, ctx, E, seed=cfg["seed"]).to(dev)
    fwd = torch.compile(model) if tc.get("compile") else model
    opt = make_optimizer(model.parameters(), tc["optimizer"], float(tc["lr"]), float(tc["weight_decay"]),
                         tc.get("betas", (0.9, 0.999)), float(tc.get("momentum", 0.0)))
    warm = int(tc.get("warmup_steps") or 0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if warm else 1.0)

    stream = DataStream(tp, E * B, ctx, bos, seed=cfg["seed"] + 10_000,
                        dataset_size=dc.get("dataset_size"), buffer_steps=int(dc.get("buffer_steps", 32)))
    ev = make_eval_set(tp, int(ec["n_sequences"]), ctx, bos, seed=cfg["seed"] + 20_000)
    refs = reference_summary(ev)
    with open(out / "reference.json", "w") as f:
        json.dump(refs, f, indent=1)
    extras = None
    if ec.get("extras"):
        extras = Extras(ec["extras"], cfg["process"], ev, probe_rows=int(ec["probe_rows"]),
                        test_frac=float(ec["test_frac"]), seed=cfg["seed"],
                        fit_rows=int(ec.get("extras_fit_rows") or 20_000),
                        fit_cells=float(ec.get("extras_fit_cells") or 4e6))
        with open(out / "extras.json", "w") as f:
            json.dump(extras.info, f, indent=1, default=float)
        if not quiet and extras.info["skipped"]:
            print("  extras skipped: " + "; ".join(f"{k} ({v})" for k, v in extras.info["skipped"].items()))
    stop_rule = tc.get("stop_after_exit")
    if stop_rule and stop_rule.get("on", "excess") == "phi" and "fisher_split" not in (ec.get("extras") or []):
        raise ValueError("train.stop_after_exit with on: phi needs eval.extras to include fisher_split")
    stop_gap = float(refs.get((stop_rule or {}).get("ref", "factored"), {}).get("mean", float("nan")))

    total = int(tc["steps"])
    ckpts = set(checkpoint_steps(total, int(ec["dense_until"]), int(ec["per_decade"]), ec.get("every")))
    weight_steps = weight_checkpoint_steps(sorted(ckpts), total, ec.get("save_weights_per_decade"))
    if ec.get("save_weights"):
        (out / "checkpoints").mkdir(exist_ok=True)
    meta = {"params_per_member": count_params(model), "tokens_per_step": E * B * ctx,
            "device": str(dev), "n_checkpoints": len(ckpts),
            "n_weight_checkpoints": len(weight_steps) if ec.get("save_weights") else 0}
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    if not quiet:
        print(f"[{cfg['name']}] {proc.name}: V={tp.V}, d={tp.d}; {meta['params_per_member']:,} params x "
              f"{E} members on {dev}; {total:,} steps, {len(ckpts)} checkpoints")

    mf = open(out / "metrics.csv", "w", newline="")
    mw = csv.DictWriter(mf, fieldnames=METRIC_FIELDS)
    mw.writeheader()
    lf = open(out / "train_log.csv", "w", newline="")
    lw = csv.writer(lf)
    lw.writerow(["step", "member", "loss"])
    per_pos: dict[str, list] = {}
    ckpt_list: list[int] = []
    stage_on = bool(ec.get("unigram_stage"))
    counts = torch.zeros(E, tp.V, dtype=torch.long, device=dev)  # tokens each member was trained to predict
    stage_log: dict[str, list] = {"mean_logp": [], "counts": []}

    run_loss = torch.zeros(E, device=dev)
    n_acc = 0
    t0 = time.time()
    eval_seconds = 0.0
    log_every = int(tc.get("log_every") or 100)
    end, stopped_at = total, None  # `end` moves earlier if train.stop_after_exit triggers
    train_prec = str(tc.get("matmul_precision") or "highest")
    if train_prec not in ("highest", "high", "medium"):
        raise ValueError(f"train.matmul_precision must be highest, high or medium, not {train_prec!r}")
    prev_prec = torch.get_float32_matmul_precision()
    model.train()
    for step in range(total + 1):
        if step in ckpts:
            te = time.time()
            torch.set_float32_matmul_precision("highest")  # evaluation always at full fp32
            model.eval()
            rows, pos, snap = evaluate(
                model, ev, proc.structure, step, probe_rows=int(ec["probe_rows"]),
                test_frac=float(ec["test_frac"]), chunk_seqs=int(ec["chunk_seqs"]),
                snapshot_points=int(ec["snapshot_points"]), seed=cfg["seed"],
                snapshot_layers=ec.get("snapshot_layers", "all"), unigram_stage=stage_on, extras=extras)
            model.train()
            mw.writerows(rows)
            mf.flush()
            ckpt_list.append(step)
            if stage_on:
                stage_log["mean_logp"].append(pos.pop("mean_logp"))
                stage_log["counts"].append(counts.cpu().numpy().copy())  # .cpu() is a view on CPU
                np.savez_compressed(out / "unigram_stage.npz", steps=np.array(ckpt_list),
                                    unigram=ev.refs["unigram"][0, 0].cpu().numpy(),
                                    **{k: np.stack(v) for k, v in stage_log.items()})
            for k, v in pos.items():
                per_pos.setdefault(k, []).append(v)
            np.savez_compressed(out / "per_position.npz", steps=np.array(ckpt_list),
                                **{k: np.stack(v) for k, v in per_pos.items()})
            np.savez_compressed(out / "snapshots" / f"step_{step:09d}.npz", step=step, **snap)
            if ec.get("save_weights") and step in weight_steps:
                torch.save({"step": step, "model": model.state_dict()},
                           out / "checkpoints" / f"step_{step:09d}.pt")
            if not quiet:
                exc = np.mean([r["value"] for r in rows if r["metric"] == "kl" and r["target"] == "bayes"])
                mem = (f", peak GPU memory {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB"
                       if dev.type == "cuda" else "")
                print(f"  step {step:>9,}  excess loss {exc:.3e}  ({time.time() - t0:,.0f}s{mem})", flush=True)
            eval_seconds += time.time() - te
            if stopped_at is None:
                excess = [r["value"] for r in rows if r["metric"] == "kl" and r["target"] == "bayes"]
                phi = [r["value"] for r in rows if r["metric"] == "fisher_split" and r["target"] == "phi"]
                tgt = stop_target(step, excess, stop_gap, total, stop_rule, phi)
                if tgt is not None:
                    stopped_at, end = step, tgt
                    ckpts.add(end)
                    weight_steps.add(end)
                    if not quiet and end < total:
                        print(f"  {stop_reason(stop_rule)} at step {step:,}: "
                              f"stopping at step {end:,} instead of {total:,}", flush=True)
        if step == end:
            break
        torch.set_float32_matmul_precision(train_prec)
        inputs, targets = stream.next()
        x, y = inputs.view(E, B, ctx), targets.view(E, B, ctx)
        if stage_on:
            ids = y + tp.V * torch.arange(E, device=dev).view(E, 1, 1)
            counts += torch.bincount(ids.reshape(-1), minlength=E * tp.V).view(E, tp.V)
        opt.zero_grad(set_to_none=True)
        if accum == 1:
            loss_e = per_member_loss(fwd(x), y)
            loss_e.sum().backward()
        else:  # equal-sized micro-batches: same gradient as the full batch, less memory
            loss_e = torch.zeros(E, device=dev)
            for i in range(accum):
                mb = slice(i * B // accum, (i + 1) * B // accum)
                part = per_member_loss(fwd(x[:, mb]), y[:, mb])
                (part.sum() / accum).backward()
                loss_e += part.detach() / accum
        opt.step()
        sched.step()
        run_loss += loss_e.detach()
        n_acc += 1
        if (step + 1) % log_every == 0:
            vals = (run_loss / n_acc).tolist()
            if any(math.isnan(v) for v in vals):
                raise FloatingPointError(f"NaN loss at step {step + 1}")
            lw.writerows([step + 1, e, v] for e, v in enumerate(vals))
            lf.flush()
            run_loss.zero_()
            n_acc = 0
    torch.set_float32_matmul_precision(prev_prec)
    mf.close()
    lf.close()
    secs = time.time() - t0
    done = {"seconds": secs, "eval_seconds": eval_seconds,
            "train_seconds_per_step": (secs - eval_seconds) / max(1, end), "steps_run": end}
    if stop_rule:
        done["stopped_early"] = bool(end < total)
        done["exit_detected_at"] = stopped_at
    if dev.type == "cuda":
        done["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
    with open(out / "done.json", "w") as f:
        json.dump(done, f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="dotted config overrides (may be repeated)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=None, help="output directory (default runs/<name>)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.name:
        cfg["name"] = a.name
    path = run(cfg, a.out, a.quiet)
    print(f"done: {path}")


if __name__ == "__main__":
    main()
