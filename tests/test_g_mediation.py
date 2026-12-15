"""The mediation and exact-filter scripts' numpy parts (no torch needed)."""
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper5_g_exact as gx  # noqa: E402
import paper5_g_mediation as gm  # noqa: E402
from paper5_noise_surprise import Exact  # noqa: E402

SPEC = yaml.safe_load(open(ROOT / "docs" / "5-factor" / "escape" / "1M+2B" / "config.yaml"))["process"]


def test_swap_part_changes_only_factor_j():
    ex = Exact(SPEC)
    rng = np.random.default_rng(0)
    x = rng.integers(0, ex.V, size=500)
    for j in range(ex.K):
        y = gm.swap_part(x, j, ex.vocab, rng)
        zx, zy = ex.split(x.copy()), ex.split(y.copy())
        assert (y >= 0).all() and (y < ex.V).all()
        assert (zx[j] != zy[j]).all()
        assert all((zx[k] == zy[k]).all() for k in range(ex.K) if k != j)


def test_factor_marginal_matches_the_token_split():
    ex = Exact(SPEC)
    rng = np.random.default_rng(1)
    P = rng.random((4, ex.V))
    P /= P.sum(1, keepdims=True)
    z = ex.split(np.arange(ex.V))
    for i in range(ex.K):
        want = np.stack([np.bincount(z[i], weights=p, minlength=ex.vocab[i]) for p in P])
        assert np.allclose(gm.factor_marginal(P, ex.vocab, i), want)


def test_fisher_is_centred():
    rng = np.random.default_rng(2)
    q = rng.random((3, 4))
    q /= q.sum(1, keepdims=True)
    u, v = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    assert np.allclose(gm.fisher(q, u + 5.0, v), gm.fisher(q, u, v))
    assert (gm.fisher(q, u, u) >= 0).all()


def test_exact_effects():
    ex = Exact(SPEC)
    rng = np.random.default_rng(3)
    tokens, beliefs = ex.sample(200, 4, rng)
    eta1, x = beliefs[:, 3], tokens[:, 3]
    same = gm.exact_effects(ex, eta1, x, x)
    for i in range(ex.K):  # no change: total = fixed = orig
        assert np.allclose(same["total"][i], same["orig"][i]) and np.allclose(same["fixed"][i], same["orig"][i])
    cf = gm.exact_effects(ex, eta1, x, gm.swap_part(x, 0, ex.vocab, rng))
    # orig is the exact prediction after x
    P = ex.predict(ex.table(beliefs[:, 4]))
    assert np.allclose(np.exp(cf["orig"][1]), gm.factor_marginal(P / P.sum(1, keepdims=True), ex.vocab, 1))
    # changing factor 0's part moves factor 1's prediction, and holding g removes part of it
    dt = cf["total"][1] - cf["orig"][1]
    df = cf["fixed"][1] - cf["orig"][1]
    q = np.exp(cf["orig"][1])
    te, med = gm.fisher(q, dt, dt).mean(), gm.fisher(q, df, dt).mean()
    assert te > 1e-8
    assert 0 < 1 - med / te <= 1 + 1e-9


def _fake_run(tmp_path):
    run = tmp_path / "a"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"process": SPEC}))
    rows = []
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    for i, j in pairs:
        for m, v in [("te", 1.0), ("med", 0.5), ("rr", 0.4)]:
            rows.append(dict(step=-1, member=-1, layer="-", direction="exact", i=i, j=j, metric=m, value=v))
    for step in [10, 100]:
        for e in range(2):
            for l in ["0", "1", "2"]:
                rows.append(dict(step=step, member=e, layer=l, direction="-", i=-1, j=-1, metric="probe_r2",
                                 value=0.0 if l == "0" else 0.6))
                for i, j in pairs:
                    share = 0.2 if step == 10 else 0.7
                    for m, v in [("te", 2.0), ("med", 2.0 * (1 - share)), ("rnd", 2.0)]:
                        rows.append(dict(step=step, member=e, layer=l, direction="pattern", i=i, j=j, metric=m, value=v))
                    if step == 100:  # the routes against the exact filter (see test_routes)
                        for m, v in [("m_tt", 1.2), ("x_tot", 0.9), ("x_rev", 0.2), ("d_dd", 0.5), ("x_g", 0.3)]:
                            rows.append(dict(step=step, member=e, layer=l, direction="pattern", i=i, j=j, metric=m,
                                             value=v))
    with open(run / "g_mediation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=gm.FIELDS)
        w.writeheader()
        w.writerows(rows)
    return run


def test_shares_plot_summary_table(tmp_path):
    run = _fake_run(tmp_path)
    M = gm.shares(gm.load(run))
    assert abs(gm.pooled_share(M, 100, "1", "pattern") - 0.7) < 1e-12
    assert abs(gm.pooled_share(M, 10, "1", "pattern") - 0.2) < 1e-12
    assert abs(gm.pooled_share(M, 100, "1", "pattern", "rnd")) < 1e-12
    assert abs(gm.pooled_share(M, -1, "-", "exact") - 0.5) < 1e-12
    groups = gm.pair_groups(gm.factor_types(run))
    assert set(groups) == {"Mess3 <- Bloch", "Bloch <- Mess3", "Bloch <- Bloch"}
    assert gm.plot(run).name == "g_mediation.png"
    s = gm.summary(run)
    assert "0" not in s["by layer"] or s["by layer"]["0"]["probe R2 (max)"] == 0.0
    assert abs(s["by layer"]["1"]["mediated, last checkpoint"] - 0.7) < 1e-12
    out = gm.study_table(tmp_path)
    row = next(csv.DictReader(open(out, encoding="utf-8")))
    assert row["run"] == "a" and row["K"] == "3" and float(row["mediated_block1"]) == 0.7
    assert row["best_stage"] in ("1", "2") and float(row["exact"]) == 0.5


def test_binned_fits_and_log_split():
    rng = np.random.default_rng(4)
    a, b, c = rng.normal(size=(3, 20000))
    y = np.tanh(a) + np.sin(b) * 0.5
    tr, te = np.arange(10000), np.arange(10000, 20000)
    assert gx.eta2(y, [a, b], 20, tr, te) > 0.95
    assert gx.eta2(y, [c], 20, tr, te) < 0.01
    # additive in singles is enough for an additive target; a function of the sum needs pooling
    f = gx.compare_forms(y, [a, b, c], tr, te)
    assert f["singles"] > 0.97
    s = np.exp(-(a + b + c) ** 2)
    f = gx.compare_forms(s, [a, b, c], tr, te)
    assert f["pooled"] > 0.95 and f["singles"] < f["star"] < f["pooled"]
    A, B = np.exp(rng.normal(size=5000)), rng.normal(size=5000)
    sp = gx.log_split(A, B)
    assert abs(sp["A"] + sp["B"] + sp["cov"] - 1) < 1e-9


def test_exact_rows_reproduce_r():
    ex = Exact(SPEC)
    rng = np.random.default_rng(5)
    tokens, beliefs = ex.sample(300, 6, rng)
    R = gx.rows(ex, tokens, beliefs, rng, 1000)
    assert R["check_r"] < 1e-12
    # g is the sigmoid of the summed evidence, up to the correlations left in the belief
    logit = np.log(R["g"]) - np.log1p(-R["g"])
    assert np.corrcoef(logit, sum(R["ell"]))[0, 1] > 0.95


def test_routes(tmp_path):
    run = _fake_run(tmp_path)
    M = gm.shares(gm.load(run))
    r = gm.routes(M, 100, "1", "pattern")
    assert abs(r["share_g"] - 0.7) < 1e-12 and abs(r["size"] - 1.2) < 1e-12
    assert abs(r["cosine"] - 0.9 / np.sqrt(1.2)) < 1e-12
    assert abs(r["revision"] - 0.5) < 1e-12 and abs(r["outside_g"] - 0.5) < 1e-12
    assert abs(r["rest"] - (0.5 - 0.2 ** 2 / 0.4)) < 1e-12 and abs(r["exact_revision"] - 0.4) < 1e-12
    assert abs(r["g_route"] - 0.3 / (1 - 2 * 0.5 + 0.4)) < 1e-12
    assert np.isnan(gm.routes(M, 10, "1", "pattern")["revision"])  # not recorded there
    row = gm.table_row(run, "a")
    assert row["revision"] == 0.5 and row["cosine"] == round(0.9 / np.sqrt(1.2), 3)


def test_exact_routes_add_up():
    """In the exact filter the g route and the revision route make up the whole effect."""
    ex = Exact(SPEC)
    rng = np.random.default_rng(6)
    tokens, beliefs = ex.sample(300, 4, rng)
    eta1, x = beliefs[:, 3], tokens[:, 3]
    cf = gm.exact_effects(ex, eta1, x, gm.swap_part(x, 1, ex.vocab, rng))
    q = np.exp(cf["orig"][0])
    tot, rev = cf["total"][0] - cf["orig"][0], cf["fixed"][0] - cf["orig"][0]
    te, med, rr = (gm.fisher(q, tot, tot).sum(), gm.fisher(q, rev, tot).sum(), gm.fisher(q, rev, rev).sum())
    gg = gm.fisher(q, tot - rev, tot - rev).sum()
    assert abs(gg - (te - 2 * med + rr)) < 1e-12 * max(1.0, te)
    assert rr > 0 and gg > 0
