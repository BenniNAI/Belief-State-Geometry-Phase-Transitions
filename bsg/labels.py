"""Names of runs in figures: the factors with their parameters, and the noise level epsilon.

    run_label("docs/5-factor/0.5")   -> '3 Mess3 (x=0.15, α=0.6) + 2 Bloch (α=1, β=3), ε = 0.5'

Every figure names its runs with these functions, never with folder, sweep or tag names (those say
where a run is stored, not what it is). No torch.
"""
from __future__ import annotations

from pathlib import Path

import yaml

KINDS = {"mess3": "Mess3", "bloch_walk": "Bloch", "rrxor": "RRXOR", "z1r": "Z1R", "coin": "Coin"}
PARAMS = {"mess3": {"x": 0.15, "alpha": 0.6}, "bloch_walk": {"alpha": 1.0, "beta": 3.0}, "coin": {"p": 0.5}}
GREEK = {"alpha": "α", "beta": "β"}
# settings outside the process, named only where two runs of one figure have the same process
SETTINGS = [("train", "lr", "lr"), ("train", "optimizer", "optimizer"), ("data", "batch_size", "batch"),
            ("data", "ctx_len", "context"), ("model", "n_layers", "layers"), ("model", "d_model", "d_model")]


def _params(factor: dict) -> tuple:
    """((name, value), ...) with the defaults of bsg.processes.build_process filled in."""
    return tuple((k, float(factor.get(k, v))) for k, v in PARAMS.get(factor["type"], {}).items())


def _named(kind: str, params) -> str:
    return KINDS.get(kind, kind) + (f" ({', '.join(f'{GREEK.get(k, k)}={v}' for k, v in params)})" if params else "")


def factors_label(process: dict, params: bool = True) -> str:
    """e.g. '3 Mess3 (x=0.15, α=0.6) + 2 Bloch (α=1, β=3)'; without params '3 Mess3 + 2 Bloch'."""
    kind = process["type"]
    if kind in ("noisy", "relabel"):
        return factors_label(process["process"], params)
    if kind == "nonergodic":
        return "mixture of " + " | ".join(factors_label(c, params) for c in process["components"])
    if kind != "product":
        return _named(kind, [(k, f"{v:g}") for k, v in _params(process)] if params else ())
    groups: dict[tuple, int] = {}  # in order of appearance
    for f in process["factors"]:
        key = (factors_label(f, params), 0) if f["type"] not in KINDS else (f["type"], _params(f) if params else ())
        groups[key] = groups.get(key, 0) + 1
    return " + ".join(f"{n} {_named(k, [(p, f'{v:g}') for p, v in ps] if ps else ())}" for (k, ps), n in groups.items())


def _epsilons(process: dict) -> tuple[float, dict | None, list[float]]:
    """(noise level, noise_dist, coupling strengths) of a process."""
    if process["type"] == "noisy":
        return float(process["eps"]), process.get("noise_dist"), _epsilons(process["process"])[2]
    parts = process.get("components") or [process]
    couplings = [float(c["eps"]) for p in parts for c in p.get("couplings") or []]
    return float(process.get("noise") or 0.0), process.get("noise_dist"), list(dict.fromkeys(couplings))


def process_label(process: dict) -> str:
    """Factors with parameters, then epsilon (and what else defines the process)."""
    eps, dist, couplings = _epsilons(process)
    out = f"{factors_label(process)}, ε = {eps:g}"
    if couplings:
        out += f", coupling {'/'.join(f'{c:g}' for c in couplings)}"
    return out + (", skewed noise" if dist and eps else "")


def config_label(cfg: dict) -> str:
    """Label of a run's config (its `name` if it has no process)."""
    return process_label(cfg["process"]) if cfg.get("process") else str(cfg.get("name", "?"))


def _config(run) -> dict:
    p = Path(run) / "config.yaml"
    return (yaml.safe_load(open(p, encoding="utf-8")) or {}) if p.exists() else {"name": Path(run).name}


def run_label(run) -> str:
    """Label of one run folder (its config.yaml)."""
    return config_label(_config(run))


def run_labels(runs) -> list[str]:
    """Labels of runs shown in one figure. Runs with the same process are told apart by the training
    settings in which they differ (SETTINGS), and numbered if there are none."""
    cfgs = [_config(r) for r in runs]
    out = [config_label(c) for c in cfgs]
    for label in {x for x in out if out.count(x) > 1}:
        same = [i for i, x in enumerate(out) if x == label]
        for section, key, name in SETTINGS:
            values = [(cfgs[i].get(section) or {}).get(key) for i in same]
            if len(set(values)) > 1:
                for i, v in zip(same, values):
                    out[i] += f", {name} {v:g}" if isinstance(v, (int, float)) else f", {name} {v}"
    for label in {x for x in out if out.count(x) > 1}:
        for n, i in enumerate([i for i, x in enumerate(out) if x == label], start=1):
            out[i] += f" (run {n})"
    return out


def study_label(runs) -> str:
    """All processes of a figure that does not show its runs one by one: every factor type with the
    values of its parameters, and every epsilon, e.g. 'Mess3 (x=0.15, α=0.6), Bloch (α=1, β=2/3), ε = 0.2/0.5'."""
    kinds: dict[str, dict[str, set]] = {}
    eps = set()
    for process in filter(None, (_config(r).get("process") for r in runs)):
        eps.add(_epsilons(process)[0])
        for f in process.get("factors") or [process]:
            for k, v in _params(f):
                kinds.setdefault(f["type"], {}).setdefault(k, set()).add(v)
    show = lambda values: "/".join(f"{v:g}" for v in sorted(values))  # noqa: E731
    names = [_named(k, [(p, show(v)) for p, v in ps.items()]) for k, ps in sorted(kinds.items(), reverse=True)]
    return ", ".join(names + ([f"ε = {show(eps)}"] if eps else []))


def two_lines(label: str) -> str:
    """The label with epsilon (and what follows it) on a second line, for narrow panels."""
    return label.replace(", ε = ", "\nε = ", 1)
