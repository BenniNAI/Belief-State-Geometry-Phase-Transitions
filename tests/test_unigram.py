"""Skewed noisy channel and the unigram-stage metrics (bsg.unigram)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import bsg.beliefs as B
from bsg.beliefs import TorchProcess, make_eval_set
from bsg.config import load_config
from bsg.export import export_run
from bsg.processes import (bloch_walk, build_process, mess3, noise_distribution, noisy_channel, product, relabel)
from bsg.sweep import expand
from bsg.train import run
from bsg.unigram import UnigramStage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import unigram_stage as script  # noqa: E402

ZIPF = {"type": "zipf", "s": 1.0, "seed": 0}


def small(dist=ZIPF, eps=0.5):
    return noisy_channel(product([mess3(0.05, 0.85), bloch_walk(1.0, 3.0)]), eps, dist=dist)


def test_noise_distribution():
    q = noise_distribution(ZIPF, 12)
    assert np.isclose(q.sum(), 1) and np.isclose(q.max() / q.min(), 12)
    assert np.array_equal(q, noise_distribution(ZIPF, 12))
    assert not np.array_equal(q, noise_distribution({**ZIPF, "seed": 1}, 12))
    assert np.allclose(noise_distribution([1, 3], 2), [0.25, 0.75])
    for bad in ({"type": "zipf", "exponent": 1}, {"type": "x"}, [1, 2, 3], [-1, 2]):
        with pytest.raises(ValueError):
            noise_distribution(bad, 2)


def test_skewed_channel():
    clean = product([mess3(0.05, 0.85), bloch_walk(1.0, 3.0)])
    p, q = small(), noise_distribution(ZIPF, 12)
    assert np.allclose(p.T_net, clean.T_net)
    assert np.allclose(p.T[5], 0.5 * clean.T[5] + 0.5 * q[5] * clean.T_net)
    assert np.allclose(p.eta0 @ p.T.sum(-1).T, 0.5 / 12 + 0.5 * q)  # unigram
    # without dist: Eq. 33, unchanged
    assert "noise_dist" not in small(None).structure
    spec = {"type": "product", "noise": 0.5, "noise_dist": ZIPF, "factors": [
        {"type": "mess3", "x": 0.05, "alpha": 0.85}, {"type": "bloch_walk"}]}
    assert np.allclose(build_process(spec).T, p.T)
    perm = np.random.default_rng(0).permutation(12)
    assert np.allclose(np.array(relabel(p, perm).structure["noise_dist"])[perm], q)


def test_skewed_factored_sampler_matches_process(monkeypatch):
    proc = small()
    monkeypatch.setattr(B, "FACTORED_SAMPLING_MIN", 0)
    tp = TorchProcess(proc)
    assert tp.factor_tps is not None
    n, V = 300_000, proc.vocab_size
    x = tp.sample(n, 2, generator=torch.Generator().manual_seed(0))
    emp = np.bincount((x[:, 0] * V + x[:, 1]).numpy(), minlength=V * V) / n
    exact = np.array([[proc.eta0 @ proc.T[a] @ proc.T[b].sum(-1) for b in range(V)] for a in range(V)]).ravel()
    assert np.all(np.abs(emp - exact) < 5 * np.sqrt(exact * (1 - exact) / n) + 1e-5)


def test_uniform_reference_only_when_it_differs_from_unigram():
    ev = make_eval_set(TorchProcess(small()), 16, 4, bos=True)
    assert torch.allclose(ev.refs["uniform"], torch.tensor(1 / 12, dtype=torch.float64))
    assert "uniform" not in make_eval_set(TorchProcess(small(None)), 16, 4, bos=True).refs


def test_stage_metrics_on_known_predictors():
    ev = make_eval_set(TorchProcess(small()), 2000, 5, bos=True)
    b, u = ev.refs["bayes"], ev.refs["unigram"]
    noise = torch.randn(2000, 5, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    models = {  # each is a "member"
        "unigram": u, "uniform": torch.full_like(u, 1 / 12), "bayes": b,
        "half": torch.softmax(0.5 * u.log(), -1),  # halfway from uniform to unigram, in logits
        "random": torch.softmax(u.log() + 0.3 * noise, -1),  # depends on the context, but uselessly
    }
    logp = torch.stack([m.log() for m in models.values()])
    stage = UnigramStage(u[0, 0], len(models), 5)
    for x, p in zip(logp.split(300, 1), b.split(300)):
        stage.update(x, p)
    r = stage.result()
    i = {k: j for j, k in enumerate(models)}
    # the split of KL(unigram || model) is exact, at every position
    kl = (u * (u.log() - logp)).sum(-1).mean(1)
    assert torch.allclose(r["static"] + r["context"], kl, atol=1e-12)
    for k in ("unigram", "uniform", "half"):  # context-free predictors
        assert r["context"][i[k]].abs().max() < 1e-12 and abs(r["signal"][i[k]]) < 1e-9
    for k, v in (("unigram", 1.0), ("uniform", 0.0), ("half", 0.5)):
        assert abs(r["slope"][i[k]] - v) < 1e-9
    assert r["static"][i["unigram"]].abs().max() < 1e-12
    assert abs(r["signal"][i["bayes"]] - 1) < 1e-9
    assert r["context"][i["bayes"], 0].abs() < 1e-12 and r["context"][i["bayes"], 1:].min() > 1e-3
    assert r["context"][i["random"]].min() > 0.02 and abs(r["signal"][i["random"]]) < 0.05
    assert abs(r["slope"][i["random"]] - 1) < 0.03


def test_no_slope_for_equal_frequencies():
    ev = make_eval_set(TorchProcess(small(None)), 50, 4, bos=True)
    stage = UnigramStage(ev.refs["unigram"][0, 0], 1, 4)
    stage.update(ev.refs["bayes"].log()[None], ev.refs["bayes"])
    assert "slope" not in stage.result()


def test_from_exported_kls(capsys):
    d = script.from_kls(Path("docs/5-factor/0.5"))
    i = d["total"].mean(1).argmin()
    assert d["steps"][i] == 997 and 0 < d["signal"][i].mean() < 0.02 and d["pos0"][i].mean() > 0.95
    script.main(["docs/5-factor/0.5"])
    assert "minimum" in capsys.readouterr().out


def test_count_errors():
    u = np.array([0.5, 0.3, 0.2])
    counts = np.array([[[0, 0, 0]], [[50, 30, 20]], [[110, 50, 40]]])
    l = np.log(np.array([u, u, [0.58, 0.22, 0.2]]))[:, None, None]  # the last one follows the second batch
    r = script.count_errors({"unigram": u, "counts": counts, "mean_logp": l})
    assert np.isnan(r["floor"][0, 0]) and abs(r["floor"][1, 0]) < 1e-12 and r["floor"][2, 0] > 0
    assert r["corr"][2, 0] > 0.9


def test_end_to_end(tmp_path):
    cfg = load_config("configs/factored_noise.yaml", [
        "device=cpu", "process.noise=0.5", "process.noise_dist={type: zipf, s: 1.0}", "data.batch_size=32", "data.ctx_len=6",
        "data.bos=true", "model.d_model=16", "model.d_mlp=32", "model.n_heads=1", "model.n_layers=1", "train.n_seeds=2",
        "train.steps=12", "eval.n_sequences=64", "eval.dense_until=3", "eval.per_decade=3", "eval.probe_rows=300",
        "eval.snapshot_points=20", "eval.unigram_stage=true"])
    out = run(cfg, tmp_path / "r", quiet=True)
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    get = lambda m, t="": np.array([float(r["value"]) for r in rows if r["metric"] == m and r["target"] == t])
    assert np.allclose(get("unigram_static") + get("context_dependence"), get("kl", "unigram"), atol=1e-9)
    assert len(get("unigram_slope")) == len(get("context_signal")) == len(get("kl", "uniform")) > 0
    z = np.load(out / "unigram_stage.npz")
    S, V = len(z["steps"]), len(z["unigram"])
    assert z["mean_logp"].shape == (S, 2, 6, V) and z["counts"].shape == (S, 2, V)
    assert np.array_equal(z["counts"].sum(-1), z["steps"][:, None] * 32 * 6 * np.ones((1, 2), int))
    assert "mean_logp" not in np.load(out / "per_position.npz").files

    # recomputing from the weights gives the same numbers on the same evaluation set
    a, b = script.from_metrics(out), script.from_weights(out, 64, torch.device("cpu"))
    assert np.array_equal(a["steps"], b["steps"])
    for k in ("total", "static", "context", "signal", "slope", "uniform", "pos0"):
        assert np.allclose(a[k], b[k], atol=1e-6), k
    k = script.from_kls(out)
    assert np.allclose(k["total"], a["total"]) and np.allclose(k["pos0"], a["pos0"])
    dest = export_run(out, tmp_path / "docs" / "r")[0].parent
    script.main([str(out), "--docs", str(tmp_path / "docs")])
    for folder in (out, dest):
        assert (folder / "unigram_stage.png").exists()
        c = list(csv.DictReader(open(folder / "unigram_stage.csv")))
        assert len(c) == 2 * S and np.isclose(float(c[-1]["total"]), a["total"][-1, 1], rtol=1e-4)
    assert (dest / "unigram_stage.npz").exists()


def test_sweep_frequencies():
    jobs = {j["sweep"]["tag"]: j for j in expand("configs/sweeps/paper5_unigram.yaml")}
    assert set(jobs) == {"3M+2B", "2B", "3M+2B_lowlr"}
    assert all(j["eval"]["unigram_stage"] for j in jobs.values())
    for tag, V, kl in (("3M+2B", 432, 0.050), ("2B", 16, 0.022)):
        p = build_process(jobs[tag]["process"])
        u = p.eta0 @ p.T.sum(-1).T
        assert p.vocab_size == V and abs(-np.log(V) - np.log(u).mean() - kl) < 1e-3
