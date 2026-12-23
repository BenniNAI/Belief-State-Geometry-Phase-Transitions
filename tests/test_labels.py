"""Run labels in figures: factors with parameters, then epsilon; never folder or sweep names."""
from pathlib import Path

import yaml

from bsg.labels import factors_label, process_label, run_label, run_labels, study_label, two_lines

M = {"type": "mess3", "x": 0.15, "alpha": 0.6}
B = {"type": "bloch_walk", "alpha": 1.0, "beta": 3.0}


def make(folder: Path, factors, noise=0.5, lr=5e-4, **process):
    folder.mkdir(parents=True)
    cfg = {"name": "some_sweep/plateau", "process": {"type": "product", "factors": factors, "noise": noise, **process},
           "train": {"lr": lr}}
    yaml.safe_dump(cfg, open(folder / "config.yaml", "w"))
    return folder


def test_factors_parameters_and_epsilon():
    p = {"type": "product", "factors": [M, M, M, B, B], "noise": 0.02}
    assert process_label(p) == "3 Mess3 (x=0.15, α=0.6) + 2 Bloch (α=1, β=3), ε = 0.02"
    assert two_lines(process_label(p)) == "3 Mess3 (x=0.15, α=0.6) + 2 Bloch (α=1, β=3)\nε = 0.02"
    assert factors_label(p, params=False) == "3 Mess3 + 2 Bloch"
    assert process_label({"type": "product", "factors": [B, {**B, "beta": 2}]}) == "1 Bloch (α=1, β=3) + 1 Bloch (α=1, β=2), ε = 0"
    assert process_label({"type": "mess3"}) == "Mess3 (x=0.15, α=0.6), ε = 0"  # defaults of build_process
    assert process_label({**p, "noise_dist": {"type": "zipf"}}).endswith("ε = 0.02, skewed noise")
    coupled = {"type": "product", "factors": [M, M], "couplings": [{"eps": 0.6, "variants": []}]}
    assert process_label(coupled) == "2 Mess3 (x=0.15, α=0.6), ε = 0, coupling 0.6"


def test_same_process_told_apart(tmp_path):
    a, b, c = make(tmp_path / "gap/a", [B, B]), make(tmp_path / "gap/b", [B, B]), make(tmp_path / "plateau/c", [M])
    base = "2 Bloch (α=1, β=3), ε = 0.5"
    assert run_label(a) == base
    assert run_labels([a, c]) == [base, "1 Mess3 (x=0.15, α=0.6), ε = 0.5"]
    assert run_labels([a, b]) == [f"{base} (run 1)", f"{base} (run 2)"]
    low = make(tmp_path / "low", [B, B], lr=1.25e-4)
    assert run_labels([a, low]) == [f"{base}, lr 0.0005", f"{base}, lr 0.000125"]


def test_study_label(tmp_path):
    runs = [make(tmp_path / "a", [M, B], 0.2), make(tmp_path / "b", [{**B, "beta": 1.5}], 0)]
    assert study_label(runs) == "Mess3 (x=0.15, α=0.6), Bloch (α=1, β=1.5/3), ε = 0/0.2"
