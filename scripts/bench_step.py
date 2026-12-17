"""Time one training step of a config under different speed settings (GPU; a few minutes).

    python scripts/bench_step.py configs/paper5_noise.yaml --set "process.factors=[{type: bloch_walk, alpha: 1.0, beta: 3.0}, {type: bloch_walk, alpha: 1.0, beta: 3.0}]" process.noise=0.2 train.grad_accum=1
    python scripts/bench_step.py configs/paper5_noise.yaml --compile     # also try torch.compile

Builds the run's model, optimizer and data stream exactly as bsg.train does, then times
(after warm-up) the data sampling alone and full steps (sample + forward + backward + Adam) with
  fp32       train.matmul_precision: highest (the default)
  tf32       train.matmul_precision: high    (training only; evaluation stays fp32)
  compile    train.compile: true, with fp32 and with tf32 (only with --compile; needs triton)
  bf16       autocast to bfloat16 (for information only: not available as a training option)
and prints seconds per step and the speed-up over fp32. Run it while no training runs on the GPU.
For how well the GPU is used, watch `nvidia-smi` during a run: well below ~90 % utilisation means
two runs at once (bsg.sweep --shard 1/2 and 2/2 in two terminals) will add throughput.

--parallel N measures that directly: fp32 steps of one run alone, then of 2..N copies started
together in separate processes (as two sweep shards would run), and prints ms/step of each copy,
the combined steps per hour relative to one run, and each copy's peak GPU memory.

    python scripts/bench_step.py configs/paper5_noise.yaml --set "process.factors=[{type: bloch_walk, alpha: 1.0, beta: 3.0}, {type: bloch_walk, alpha: 1.0, beta: 3.0}]" process.noise=0.5 train.grad_accum=1 --parallel 3
"""
from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsg.beliefs import DataStream, TorchProcess  # noqa: E402
from bsg.config import load_config  # noqa: E402
from bsg.model import EnsembleTransformer, ModelConfig, make_optimizer, per_member_loss  # noqa: E402
from bsg.processes import build_process  # noqa: E402
from bsg.train import _device  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bench(cfg, n_steps: int, prec: str, compile_: bool, bf16: bool, sample_only: bool = False,
          start_at: float | None = None) -> float:
    dev = _device(cfg)
    torch.manual_seed(0)
    tp = TorchProcess(build_process(cfg["process"]), dev)
    dc, mc, tc = cfg["data"], cfg["model"], cfg["train"]
    bos, ctx, E, B = bool(dc["bos"]), int(dc["ctx_len"]), int(tc["n_seeds"]), int(dc["batch_size"])
    accum = int(tc.get("grad_accum") or 1)
    stream = DataStream(tp, E * B, ctx, bos, seed=1, buffer_steps=int(dc.get("buffer_steps", 32)))
    model = EnsembleTransformer(ModelConfig(**mc), tp.V + int(bos), tp.V, ctx, E, seed=0).to(dev)
    fwd = torch.compile(model) if compile_ else model
    opt = make_optimizer(model.parameters(), tc["optimizer"], float(tc["lr"]), float(tc["weight_decay"]),
                         tc.get("betas", (0.9, 0.999)), float(tc.get("momentum", 0.0)))
    torch.set_float32_matmul_precision(prec)
    amp = (lambda: torch.autocast(dev.type, dtype=torch.bfloat16)) if bf16 else contextlib.nullcontext

    def step():
        inputs, targets = stream.next()
        if sample_only:
            return
        x, y = inputs.view(E, B, ctx), targets.view(E, B, ctx)
        opt.zero_grad(set_to_none=True)
        for i in range(accum):
            mb = slice(i * B // accum, (i + 1) * B // accum)
            with amp():
                loss = per_member_loss(fwd(x[:, mb]), y[:, mb]).sum() / accum
            loss.backward()
        opt.step()

    warm = 40 if compile_ else 10
    for _ in range(warm):
        step()
    sync(dev)
    if start_at is not None:  # --parallel: all copies time the same stretch
        late = time.time() - start_at
        if late > 0:
            print(f"LATE {late:.1f}", flush=True)
        time.sleep(max(0.0, -late))
    t = time.perf_counter()
    for _ in range(n_steps):
        step()
    sync(dev)
    torch.set_float32_matmul_precision("highest")
    return (time.perf_counter() - t) / n_steps


def parallel(a, cfg, dev, n_max: int) -> None:
    """One run alone, then 2..n_max copies at once, each in its own process (fp32 steps)."""
    cmd = [sys.executable, str(Path(__file__).resolve()), a.config, "--steps", str(a.steps), "--worker"]
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        print(f"GPU memory: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB", flush=True)
    base = None
    for n in range(1, n_max + 1):
        start = ["--start-at", str(time.time() + a.start_delay)] + (["--set", *a.set] if a.set else [])
        print(f"  {n} at once: starting; timing begins in {a.start_delay:.0f} s, then {a.steps} steps "
              f"(result in ~{a.start_delay / 60 + a.steps * 0.25 * n / 60:.0f} min) ...", flush=True)
        procs = [subprocess.Popen(cmd + start, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for _ in range(n)]
        res = []
        for p in procs:
            out, err = p.communicate()
            line = next((ln for ln in out.splitlines() if ln.startswith("RESULT ")), None)
            if p.returncode or line is None:
                print(f"  {n} at once: a copy failed (exit {p.returncode}): {(err or out).strip()[-400:]}")
                return
            res.append([float(v) for v in line.split()[1:]])
            late = [ln for ln in out.splitlines() if ln.startswith("LATE ")]
            if late:
                print(f"  warning: a copy was still warming up {late[0].split()[1]} s after the common start; "
                      f"raise --start-delay")
        secs = [r[0] for r in res]
        rate = sum(1 / s_ for s_ in secs)  # steps per second, all copies together
        base = base or rate
        print(f"  {n} at once: " + ", ".join(f"{s_ * 1e3:.1f}" for s_ in secs) + " ms/step each; "
              f"combined {rate * 3600:,.0f} steps/h = {rate / base:4.2f}x one run; "
              f"peak memory " + ", ".join(f"{r[1]:.1f}" for r in res) + " GB", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--compile", action="store_true", help="also time torch.compile variants")
    ap.add_argument("--parallel", type=int, default=0, metavar="N",
                    help="time 1..N copies of the run at once, each in its own process (fp32)")
    ap.add_argument("--start-delay", type=float, default=60.0,
                    help="--parallel: seconds from launch until all copies start timing (after their warm-up)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)  # one copy for --parallel
    ap.add_argument("--start-at", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    dev = _device(cfg)
    if a.worker:
        s = bench(cfg, a.steps, prec="highest", compile_=False, bf16=False, start_at=a.start_at)
        mem = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
        print(f"RESULT {s} {mem}", flush=True)
        return
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    E, B, ctx = cfg["train"]["n_seeds"], cfg["data"]["batch_size"], cfg["data"]["ctx_len"]
    print(f"{name}; {E} members x {B} sequences x ctx {ctx}, grad_accum {cfg['train'].get('grad_accum')}; "
          f"{a.steps} steps each", flush=True)
    if a.parallel:
        parallel(a, cfg, dev, a.parallel)
        return
    variants = [("sampling only", dict(prec="highest", compile_=False, bf16=False, sample_only=True)),
                ("fp32", dict(prec="highest", compile_=False, bf16=False)),
                ("tf32", dict(prec="high", compile_=False, bf16=False))]
    if a.compile:
        variants += [("compile fp32", dict(prec="highest", compile_=True, bf16=False)),
                     ("compile tf32", dict(prec="high", compile_=True, bf16=False))]
    variants += [("bf16 (info)", dict(prec="highest", compile_=False, bf16=True))]
    base = None
    for label, kw in variants:
        try:
            s = bench(cfg, a.steps, **kw)
        except Exception as exc:  # noqa: BLE001 - e.g. no triton for compile
            print(f"  {label:<14} failed: {exc!r}"[:300])
            continue
        if label == "fp32":
            base = s
        rel = f"  {base / s:4.2f}x vs fp32" if base and label != "sampling only" else ""
        print(f"  {label:<14} {s * 1e3:8.1f} ms/step{rel}", flush=True)


if __name__ == "__main__":
    main()
