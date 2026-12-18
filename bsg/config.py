"""Config loading: YAML files merged over defaults, plus dotted command-line overrides
such as `--set train.lr=3e-4 process.noise=0.1 process.components.0.factors.1.x=0.2`."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

DEFAULTS = {
    "name": None,
    "seed": 0,
    "device": None,  # default: cuda if available, else cpu
    "out_dir": "runs",
    "process": None,
    "data": {
        "ctx_len": 10,
        "bos": False,  # prepend a BOS token (input position t has then seen t tokens)
        "batch_size": 64,  # sequences per step *per member*
        "dataset_size": None,  # None = fresh sequences every step; int = fixed finite dataset
        "buffer_steps": 32,  # batches sampled at once (speed only)
    },
    "model": {
        "n_layers": 4, "d_model": 64, "n_heads": 1, "d_head": None, "d_mlp": 256,
        "act": "relu", "norm": "layernorm", "pos": "learned", "init_std": 0.02,
        "attn_only": False,
    },
    "train": {
        "n_seeds": 4,  # ensemble members trained in parallel (seeds seed..seed+n-1)
        "steps": 10_000,
        "optimizer": "adam",  # sgd | adam | adamw
        "lr": 1e-3,
        "weight_decay": 0.0,
        "betas": [0.9, 0.999],
        "momentum": 0.0,
        "warmup_steps": 0,
        "grad_accum": 1,  # split each batch into this many micro-batches (same gradient, less memory)
        "log_every": 100,
        "compile": False,  # torch.compile the model (Linux + CUDA recommended)
        # "highest" = full fp32 matmuls; "high" = TF32 matmuls during training only (much faster on
        # Ampere and newer GPUs). Evaluation (KLs, probes) always runs at "highest".
        "matmul_precision": "highest",
        # None = always train for `steps`. {ref: factored, frac: 0.5, margin: 0.5}: once every member's
        # excess loss is below frac x KL(bayes || ref), train margin x the steps so far more, then stop.
        # {ref: factored, on: phi, level: 0.5, margin: 2}: the same once every member's fraction
        # towards Bayes (eval.extras fisher_split) is >= level (bsg.train.stop_target).
        "stop_after_exit": None,
    },
    "eval": {
        "n_sequences": 2048,
        "dense_until": 50,  # evaluate every step up to here
        "per_decade": 20,  # then this many log-spaced checkpoints per decade
        "every": None,  # optionally also every N steps
        "probe_rows": 50_000,  # (sequence, position) pairs used for probes
        "test_frac": 0.2,
        "chunk_seqs": 256,
        "snapshot_points": 2000,
        "snapshot_layers": "all",  # or a list, e.g. ["final", "concat"]
        # also record whether the model only predicts token frequencies (bsg.unigram): extra metrics and
        # unigram_stage.npz (mean log-probabilities per position and token, training token counts)
        "unigram_stage": False,
        # extra order parameters at every evaluation, for uncoupled products (bsg.extras): any of
        # fisher_split, fisher_pairs, g_shortcut, noise_probes, loglinear_probes; extras.json holds the exact side
        "extras": [],
        "extras_fit_rows": 20_000,  # rows for the fits on the output (fisher_split, fisher_pairs, g_shortcut) ...
        "extras_fit_cells": 4_000_000,  # ... at most this many / V of them (GPU memory ~ 8 bytes x cells x directions: ~10, + 1 per pair with fisher_pairs, + 2 + K (K + 1) / 2 for K factors)
        "save_weights": True,
        "save_weights_per_decade": None,  # None = weights at every checkpoint; k = sparse log-spaced subset + final
    },
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "process":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value):
    parts = key.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node[int(p)] if isinstance(node, list) else node.setdefault(p, {})
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def get_dotted(cfg: dict, key: str):
    node = cfg
    for p in key.split("."):
        node = node[int(p)] if isinstance(node, list) else node[p]
    return node


def parse_overrides(items) -> list[tuple[str, object]]:
    out = []
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"override must look like key=value, got {it!r}")
        k, v = it.split("=", 1)
        val = yaml.safe_load(v)
        if isinstance(val, str):  # YAML 1.1 reads "3e-4" as a string
            try:
                val = float(val)
            except ValueError:
                pass
        out.append((k.strip(), val))
    return out


# Top-level keys besides those in DEFAULTS: `sweep` is added by bsg.sweep and saved in config.yaml.
_EXTRA_TOP_KEYS = {"sweep"}


def check_keys(cfg: dict) -> None:
    """Raise on keys that nothing reads, e.g. `train_steps` instead of `train.steps`, so a typo in
    a config file or a --set override stops the run instead of being silently ignored. Checks the
    top level and the sections data / model / train / eval (not `process`, whose keys depend on
    the process type)."""
    bad = [k for k in cfg if k not in DEFAULTS and k not in _EXTRA_TOP_KEYS]
    for sec, allowed in DEFAULTS.items():
        if isinstance(allowed, dict) and isinstance(cfg.get(sec), dict):
            bad += [f"{sec}.{k}" for k in cfg[sec] if k not in allowed]
    if bad:
        import difflib
        known = [k for k in DEFAULTS] + [f"{s}.{k}" for s, d in DEFAULTS.items() if isinstance(d, dict) for k in d]
        hints = []
        for b in bad:
            close = difflib.get_close_matches(b.replace("_", "."), known, n=1) or \
                difflib.get_close_matches(b, known, n=1)
            hints.append(f"{b!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise ValueError("unknown config key(s): " + ", ".join(hints))


def load_config(path: str | Path | None = None, overrides=None, extra: dict | None = None) -> dict:
    user = {}
    if path is not None:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user)
    if extra:
        cfg = deep_merge(cfg, extra)
    for item in overrides or []:
        k, v = parse_overrides([item])[0] if isinstance(item, str) else item
        set_dotted(cfg, k, v)
    check_keys(cfg)
    if cfg["process"] is None:
        raise ValueError("config must define a `process`")
    if not cfg["name"]:
        cfg["name"] = Path(path).stem if path else "run"
    return cfg


def checkpoint_steps(total: int, dense_until: int = 50, per_decade: int = 20, every=None) -> list[int]:
    s = set(range(0, min(dense_until, total) + 1))
    if per_decade and total > 1:
        k = int(np.ceil(per_decade * np.log10(total))) + 1
        s.update(int(round(x)) for x in np.logspace(0, np.log10(total), k))
    if every:
        s.update(range(0, total + 1, int(every)))
    s.add(total)
    return sorted(x for x in s if 0 <= x <= total)
