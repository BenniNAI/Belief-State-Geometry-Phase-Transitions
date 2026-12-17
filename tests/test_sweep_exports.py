"""Every sweep exports its runs to docs/ (CLAUDE.md), each run to a folder of its own."""
import json
import sys
from pathlib import Path

import pytest
import yaml

import bsg.sweep as sweep_mod
from bsg.scaling import write_sweep
from bsg.sweep import expand, export_name

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import noise_scaling as ns  # noqa: E402

SWEEPS = sorted((ROOT / "configs" / "sweeps").rglob("*.yaml"))


def destinations():
    """{export folder: run name} for every run of every shipped sweep."""
    out = {}
    for p in SWEEPS:
        export = yaml.safe_load(open(p, encoding="utf-8")).get("export")
        assert export and Path(export).parts[0] == "docs", f"{p.name}: no export folder in docs/"
        for job in expand(p):
            dest = (Path(export) / export_name(job)).as_posix()
            assert dest not in out, f"{job['name']} and {out[dest]} both export to {dest}"
            out[dest] = job["name"]
    return out


def test_every_sweep_exports_to_docs_without_collisions():
    assert len(destinations()) > 80


def test_exported_5_factor_runs_are_where_their_sweep_puts_them():
    """Otherwise the sweep would export a second copy next to the existing one."""
    where = {name: dest for dest, name in destinations().items()}
    found = 0
    for cfg in (ROOT / "docs" / "5-factor").rglob("config.yaml"):
        name = yaml.safe_load(open(cfg, encoding="utf-8"))["name"]
        assert where[name] == cfg.parent.relative_to(ROOT).as_posix()
        found += 1
    assert found >= 14


def test_export_name_for_a_case(tmp_path, monkeypatch):
    base = (ROOT / "configs" / "factored_noise.yaml").as_posix()
    (tmp_path / "s.yaml").write_text(
        f"base: {base}\nname: s\nexport: {(tmp_path / 'docs').as_posix()}\ngrid:\n  seed: [0, 1]\n"
        "cases:\n  - {_tag: a, _export: x, process.noise: 0.1}\n  - {_tag: b, process.noise: 0.2}\n")
    trained, exported = [], []

    def fake_run(cfg, out):
        trained.append(cfg["name"])
        out.mkdir(parents=True)
        json.dump({}, open(out / "done.json", "w"))

    def fake_export(run, dest):
        exported.append(dest.relative_to(tmp_path / "docs").as_posix())
        dest.mkdir(parents=True)
        json.dump({}, open(dest / "done.json", "w"))

    monkeypatch.setattr(sweep_mod, "run", fake_run)
    monkeypatch.setattr(sweep_mod, "export_run", fake_export)
    argv = [str(tmp_path / "s.yaml"), "--set", f"out_dir={(tmp_path / 'runs').as_posix()}"]
    sweep_mod.main(argv)
    assert trained == ["s/a,seed=0", "s/a,seed=1", "s/b,seed=0", "s/b,seed=1"]  # _export leaves run names alone
    assert exported == ["x,seed=0", "x,seed=1", "b,seed=0", "b,seed=1"]
    # runs trained before the sweep had an export folder: exported by a rerun, not trained again
    (tmp_path / "docs" / "x,seed=1" / "done.json").unlink()
    (tmp_path / "docs" / "x,seed=1").rmdir()
    sweep_mod.main(argv)
    assert len(trained) == 4 and exported[4:] == ["x,seed=1"]

    # --only: just the named run tags
    trained.clear()
    fresh = [str(tmp_path / "s.yaml"), "--set", f"out_dir={(tmp_path / 'runs2').as_posix()}"]
    sweep_mod.main(fresh + ["--only", "b,seed=1"])
    assert trained == ["s/b,seed=1"]
    with pytest.raises(ValueError, match="no run tagged"):
        sweep_mod.main(fresh + ["--only", "nope"])


@pytest.mark.parametrize("batch, folder", [([], "docs/noise_scaling"), (["--batch", "25000"], "docs/noise_scaling/b25000")])
def test_noise_scaling_stages_export_per_batch(batch, folder, capsys, monkeypatch):
    for name in ("ARGS", "EXTRA", "RUNS", "OUT_SW"):  # set by main; restored afterwards
        monkeypatch.setattr(ns, name, getattr(ns, name))
    ns.main(["fitcheck", "window", "pilot", "plan", "adam", "sgd", "--dry-run", *batch])
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("+") and "--export" in l]
    got = [l.split("--export ")[1].split()[0] for l in lines]
    stages = ["fitcheck", "window", "pilot", "adam", "adam", "sgd_lrscan", "sgd"]  # adam: plan, then the sweep
    assert got == [f"{folder}/{s}" for s in stages]


def test_written_sweep_keeps_its_export_folder(tmp_path):
    table = [{"eps": 0.02, "steps_lr0.0005": 1000}]
    write_sweep(tmp_path / "s.yaml", "../x.yaml", "s", table, [5e-4], {}, "# test\n", "docs/noise_scaling/b5000/adam")
    assert yaml.safe_load(open(tmp_path / "s.yaml"))["export"] == "docs/noise_scaling/b5000/adam"
