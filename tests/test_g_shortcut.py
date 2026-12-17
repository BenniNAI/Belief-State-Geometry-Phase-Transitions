"""Tests for scripts/paper5_g_shortcut.py (numpy parts; no torch)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper5_g_shortcut as gs  # noqa: E402
from paper5_noise_surprise import Exact  # noqa: E402

SPEC = yaml.safe_load(open(ROOT / "docs" / "5-factor" / "escape" / "1M+2B" / "config.yaml"))["process"]


def sample_rows(n=300, L=6, seed=0):
    ex = Exact(SPEC)
    tokens, beliefs = ex.sample(n, L, np.random.default_rng(seed))
    fact = ex.factored(tokens)
    t = L
    f = np.maximum(ex.predict(ex.table(fact[:, t])), 1e-300)
    b = np.maximum(ex.predict(ex.table(beliefs[:, t])), 1e-300)
    return ex, (beliefs[:, t - 2], beliefs[:, t - 1], tokens[:, t - 2], tokens[:, t - 1], f, b)


def test_conditional_mean():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 5000).astype(float)
    y = x ** 2  # a function of x, which takes four values
    assert np.allclose(gs.conditional_mean(y, [x], 10), y)
    z = rng.random(5000)
    m = gs.conditional_mean(z, [x], 10)
    assert abs(m.mean() - z.mean()) < 1e-12 and m.var() < z.var()


def test_split_mixture_is_bayes_and_true_r_gives_first_order(monkeypatch):
    ex, args = sample_rows()
    sp = gs.split(ex, *args)
    assert sp["checks"]["mixture vs Bayes"] < 1e-10 and sp["checks"]["first order"] < 1e-10
    for name, d in sp["proxies"].items():
        assert np.allclose(d["proxy"] + d["resid"], sp["P"]["first order"])
        assert d["eta2"] <= 1 + 1e-12
    # with rhat = r the proxy is Bayes's own first-order part and nothing is left over
    import bsg.exact
    monkeypatch.setattr(bsg.exact, "conditional_mean", lambda y, cols, n_bins: y)
    sp = gs.split(ex, *args)
    for d in sp["proxies"].values():
        assert np.abs(d["resid"]).max() < 1e-8


def test_proxy_fit_of_bayes_matches_fisher_split():
    ex, args = sample_rows()
    f = args[4]
    sp = gs.split(ex, *args)
    for name in gs.PROXIES:
        fit = gs.proxy_fit(f, sp, name)
        coef, _ = fit.fit(sp["P"]["bayes"])
        assert all(abs(coef[k] - fit.beta[k]) < 1e-10 for k in coef)
        # a model that is exactly Bayes takes every part fully
        assert all(abs(coef[k] / fit.beta[k] - 1) < 1e-8 for k in coef)
    s = gs.exact_summary(f, sp, 1.0)
    for name in gs.PROXIES:
        assert -1 <= s[name]["correlation proxy-resid"] <= 1
        assert s[name]["proxy share of gap"] >= 0 and s[name]["resid share of gap"] >= 0


def fake_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for step in (0, 100, 1000):
        for e in range(2):
            rows.append(dict(step=step, member=e, proxy="-", target="frac:first order", value=step / 1000))
            for pr in gs.PROXIES:
                for t, v in [("frac:proxy", step / 1000), ("frac:resid", step / 2000), ("resid", 0.01)]:
                    rows.append(dict(step=step, member=e, proxy=pr, target=t, value=v))
    with open(run / "g_shortcut.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gs.FIELDS)
        w.writeheader()
        w.writerows(rows)
    info = {pr: {"eta2 of r": 0.9, "proxy share of gap": 0.1, "resid share of gap": 0.02,
                 "correlation proxy-resid": 0.1} for pr in gs.PROXIES}
    (run / "g_shortcut.json").write_text(json.dumps(info))
    return run


def test_plot_and_table(tmp_path):
    run = fake_run(tmp_path)
    assert gs.plot(run).exists()
    row = gs.table_row(run, "run")
    assert row["last_step"] == 1000 and row["proxy_g"] == 1.0 and row["resid_g"] == 0.5
    assert row["eta2_gg"] == 0.9
    out = gs.study_table(tmp_path)
    assert list(csv.DictReader(open(out)))[0]["run"] == "run"


def test_exact_rows_on_a_docs_run():
    res = gs.exact_rows(ROOT / "docs" / "5-factor" / "escape" / "1M+2B", n_seq=40, n_rows=300)
    assert res["checks"]["mixture vs Bayes"] < 1e-10
    assert 0 < res["g"]["eta2 of r"] <= 1
