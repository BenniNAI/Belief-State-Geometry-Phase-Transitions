import json
import math

import numpy as np
import pytest
import yaml

from bsg.config import checkpoint_steps, load_config
from bsg.scaling import (analyse, fit_slope, onset_n95, pick_lr, plan, run_times, theory_at, load_theory,
                         write_sweep)
from bsg.sweep import expand
from bsg.train import run, weight_checkpoint_steps

TINY = ["train.n_seeds=2", "data.batch_size=16", "eval.n_sequences=64", "eval.probe_rows=1000",
        "eval.dense_until=2", "eval.per_decade=4", "eval.snapshot_points=100", "device=cpu",
        "model.d_model=32", "model.d_mlp=64", "model.n_heads=2", "model.d_head=16", "model.n_layers=2",
        "train.log_every=4", "train.grad_accum=1"]


def test_onset_n95_detects_sustained_rise():
    steps = np.arange(20) * 10
    n95 = np.array([20, 15, 8, 6, 6, 7, 6, 6, 8, 6, 6, 6, 8, 8, 9, 10, 11, 11, 12, 12])
    t, lvl = onset_n95(steps, n95, entry_idx=3)
    assert lvl == 6 and t == 120  # the single blip at index 8 is not sustained
    t, _ = onset_n95(steps, np.full(20, 6), entry_idx=3)
    assert math.isnan(t)


def test_fit_slope_recovers_exponent():
    rng = np.random.default_rng(0)
    x = np.repeat(np.log([1e-5, 3e-5, 1e-4, 3e-4, 1e-3]), 4)
    y = -0.7 * x + 2 + 0.05 * rng.standard_normal(len(x))
    f = fit_slope(x, y, np.round(x, 6), n_boot=500)
    assert f["slope"] == pytest.approx(-0.7, abs=0.05)
    assert f["lo"] < f["slope"] < f["hi"] and f["hi"] - f["lo"] < 0.1 and f["n_groups"] == 5


def test_weight_checkpoint_subset():
    ck = checkpoint_steps(100_000, 50, 40)
    assert weight_checkpoint_steps(ck, 100_000, None) == set(ck)
    w = weight_checkpoint_steps(ck, 100_000, 3)
    assert w <= set(ck) and {0, 100_000} <= w
    assert 10 <= len(w) <= 18 < len(ck)


def test_sweep_cases():
    jobs = expand("configs/sweeps/noise_scaling_adam.yaml")
    assert len(jobs) == 16 and len({j["name"] for j in jobs}) == 16
    assert {j["train"]["lr"] for j in jobs} == {2.5e-4, 5e-4}
    assert all(j["train"]["n_seeds"] == 4 for j in jobs)
    assert all(j["data"]["batch_size"] == 5000 and j["train"]["grad_accum"] == 2 for j in jobs)
    pilot = expand("configs/sweeps/noise_scaling_pilot.yaml")
    assert sorted((j["process"]["noise"], j["train"]["lr"]) for j in pilot) == [(0.002, 5e-4), (0.02, 5e-4), (0.02, 1e-3)]
    assert all(j["data"]["batch_size"] == 5000 and j["train"]["stop_after_exit"] for j in pilot)
    assert len(expand("configs/sweeps/noise_scaling_sgd_lrscan.yaml")) == 5
    sgd = expand("configs/sweeps/noise_scaling_sgd.yaml")
    assert len(sgd) >= 4 and all(j["train"]["optimizer"] == "sgd" and j["train"]["momentum"] == 0 for j in sgd)


def test_theory_csv_covers_grid():
    th = load_theory("docs/noise_scaling/theory_sharp.csv")
    for j in expand("configs/sweeps/noise_scaling_adam.yaml"):
        e = j["process"]["noise"]
        assert np.isclose(th["eps"], e).any(), e  # exact grid points, no interpolation
        assert theory_at(th, e)["dL_tok"] > 0


@pytest.fixture(scope="module")
def tiny_sweep(tmp_path_factory):
    root = tmp_path_factory.mktemp("ns")
    for eps, lr in ((0.02, 5e-4), (0.2, 5e-4), (0.2, 2.5e-4)):
        cfg = load_config("configs/noise_scaling.yaml",
                          TINY + [f"process.noise={eps}", f"train.lr={lr}", "train.steps=30",
                                  "eval.save_weights_per_decade=1"])
        run(cfg, root / f"noise={eps},lr={lr}", quiet=True)
    return root


def test_sparse_weights_written(tiny_sweep):
    d = tiny_sweep / "noise=0.02,lr=0.0005"
    saved = sorted(p.name for p in (d / "checkpoints").glob("*.pt"))
    meta = json.load(open(d / "meta.json"))
    assert "step_000000030.pt" in saved and len(saved) == meta["n_weight_checkpoints"] < meta["n_checkpoints"]
    assert {"eval_seconds", "train_seconds_per_step"} <= set(json.load(open(d / "done.json")))


def test_run_times_and_analysis(tiny_sweep, tmp_path):
    rows = run_times(tiny_sweep / "noise=0.02,lr=0.0005")
    assert len(rows) == 2
    for r in rows:
        assert r["eps"] == 0.02 and r["batch_size"] == 16
        for t in ("t_entry", "t_onset_n95", "t_exit90", "t_exit50"):
            assert r[f"{t}_censored"] == int(not np.isfinite(r[t]))
    rows, fits = analyse([tiny_sweep], "docs/noise_scaling/theory_sharp.csv", tmp_path, n_boot=50)
    assert (tmp_path / "scaling.csv").exists() and (tmp_path / "scaling_fits.csv").exists()
    assert (tmp_path / "scaling_t_onset_n95.png").exists()
    assert all(np.isfinite(r["dL_tok"]) for r in rows)
    assert {(f["optimizer"], f["lr"]) for f in fits} == {("adam", 5e-4), ("adam", 2.5e-4)}


def test_plan_and_pick_lr(tiny_sweep, tmp_path, monkeypatch):
    import bsg.scaling as sc

    real = sc.run_times

    def fake(run, ref="factored"):  # real bookkeeping, synthetic onset: 1000 steps at eps 0.2
        rows = real(run, ref)
        for r in rows:
            r["t_onset_n95"] = 1000.0 if r["eps"] == 0.2 else float("nan")
            r["t_onset_n95_censored"] = int(r["eps"] != 0.2)
        return rows

    monkeypatch.setattr(sc, "run_times", fake)
    table, info = plan(tiny_sweep, "docs/noise_scaling/theory_sharp.csv", [0.002, 0.02], [2.5e-4, 5e-4], 4,
                       safety=2.0, slope=-1.0, max_steps=10 ** 9)
    assert info["anchor_eps"] == 0.2 and info["anchor_t"] == 1000.0 and info["anchor_lr"] == 5e-4
    from bsg.scaling import pilot_summary

    ps = pilot_summary(tiny_sweep)
    assert len(ps) == 3 and {p["lr"] for p in ps} == {5e-4, 2.5e-4}
    assert all(p["n"] == 2 and p["failed"] == 0 for p in ps)
    th = load_theory("docs/noise_scaling/theory_sharp.csv")
    r = {row["eps"]: row for row in table}
    want = 2 * 1000 * theory_at(th, 0.2)["dL_tok"] / theory_at(th, 0.002)["dL_tok"]
    assert r[0.002]["steps_lr0.0005"] == pytest.approx(want, rel=0.06)
    assert r[0.002]["steps_lr0.00025"] == pytest.approx(2 * r[0.002]["steps_lr0.0005"], rel=0.06)
    assert r[0.002]["t_pred_slope_-1"] > r[0.002]["t_pred_slope_-0.5"] > r[0.02]["t_pred_slope_-0.5"]
    monkeypatch.setattr(sc, "run_times", real)
    write_sweep(tmp_path / "new" / "s.yaml", "../x.yaml", "s", table, [5e-4], {"train.n_seeds": 4}, "# test\n")
    doc = yaml.safe_load(open(tmp_path / "new" / "s.yaml"))
    assert len(doc["cases"]) == 2 and doc["set"] == {"train.n_seeds": 4}
    lr, rows = pick_lr(tiny_sweep)
    assert lr in (None, 2.5e-4, 5e-4) and len(rows) == 3


def test_fit_all_per_arm_and_censoring():
    from bsg.scaling import fit_all

    rng = np.random.default_rng(1)
    rows = []
    for lr, k in ((5e-4, -0.5), (2.5e-4, -1.0)):
        for dl in (1e-5, 3e-5, 1e-4, 3e-4):
            for m in range(4):
                t = 1e3 * (dl / 1e-4) ** k * math.exp(0.02 * rng.standard_normal())
                r = {"optimizer": "adam", "lr": lr, "eps": dl, "dL_tok": dl, "dL_seq": 8 * dl, "s1_top": math.sqrt(dl),
                     "batch_size": 25000}
                for tk in ("t_onset_n95", "t_exit90", "t_exit50"):
                    cens = int(m == 3 and dl == 1e-5)
                    r[tk], r[f"{tk}_censored"] = (float("nan") if cens else t), cens
                rows.append(r)
    fits = {(f["lr"], f["time"], f["fit"]): f for f in fit_all(rows, n_boot=200)}
    a = fits[(5e-4, "t_onset_n95", "lnT_vs_ln_dL_tok")]
    b = fits[(2.5e-4, "t_onset_n95", "lnT_vs_ln_dL_tok")]
    assert a["slope"] == pytest.approx(-0.5, abs=0.03) and b["slope"] == pytest.approx(-1.0, abs=0.03)
    assert a["n"] == 15 and a["n_censored"] == 1 and a["n_total"] == 16
    assert fits[(5e-4, "t_onset_n95", "lnT_vs_ln_s1")]["slope"] == pytest.approx(-1.0, abs=0.06)


def test_stop_target_rule():
    from bsg.train import stop_target

    rule = {"frac": 0.5, "margin": 0.5}
    assert stop_target(100, [0.4, 0.45], 1.0, 10_000, rule) == 150
    assert stop_target(100, [0.4, 0.6], 1.0, 10_000, rule) is None  # every member must have escaped
    assert stop_target(9000, [0.1], 1.0, 10_000, rule) == 10_000  # never beyond the budget
    assert stop_target(1, [0.1], 1.0, 100, rule) == 2  # at least one more step
    assert stop_target(0, [0.1], 1.0, 100, rule) is None
    assert stop_target(100, [0.1], 1.0, 10_000, None) is None


@pytest.mark.parametrize("frac,stops", [(1e9, True), (1e-12, False)])
def test_early_stop_in_training(tmp_path, frac, stops):
    cfg = load_config("configs/noise_scaling.yaml",
                      TINY + ["train.steps=30", f"train.stop_after_exit.frac={frac}", "eval.save_weights_per_decade=1"])
    out = run(cfg, tmp_path / "r", quiet=True)
    done = json.load(open(out / "done.json"))
    steps = sorted({int(l.split(",")[0]) for l in open(out / "metrics.csv").read().splitlines()[1:]})
    assert done["stopped_early"] is stops
    assert steps[-1] == (2 if stops else 30) and done["steps_run"] == steps[-1]
    assert (out / "checkpoints" / f"step_{steps[-1]:09d}.pt").exists()
    if stops:
        assert done["exit_detected_at"] == 1


def test_runner_batch_and_micro(monkeypatch):
    import sys
    import types

    sys.path.insert(0, "scripts")
    import noise_scaling as ns

    monkeypatch.setattr(ns, "ARGS", types.SimpleNamespace(micro=25_000))
    for batch, acc2, acc4 in ((25_000, 2, 4), (5_000, 1, 1)):
        monkeypatch.setattr(ns, "EXTRA", [f"data.batch_size={batch}"])
        assert ns._batch() == batch and ns._accum(2) == acc2 and ns._accum(4) == acc4
    ns.ARGS.micro = 12_500
    assert ns._accum(4) == 2  # 5000 x 4 seeds on an 8 GB GPU
    monkeypatch.setattr(ns, "EXTRA", [])
    assert ns._batch() == 5000
