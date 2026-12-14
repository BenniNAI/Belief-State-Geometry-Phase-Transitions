"""scripts/paper5_fisher_split.py: the exact parts of the step to Bayes and the Fisher fit (numpy only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper5_fisher_split as fs  # noqa: E402
import paper5_loglinear as ll  # noqa: E402

HMM = [True, True, True, False, False]


@pytest.fixture(scope="module")
def setup():
    G, E, a, b = ll.sample_tables(0.5, n_seq=150, ctx=8, seed=3)
    predict = lambda Q: ll.predict(Q, E, a, b)
    bayes = predict(G)
    # a stand-in for `factored`: the true marginals pulled towards uniform, then multiplied
    # (the factored filter is flatter than the exact marginals)
    Gs = G.reshape(-1, *ll.SHAPE)
    flat = 1.0
    for i, n in enumerate(ll.SHAPE):
        m = fs._msum(Gs, (i,), 5)
        m = 0.9 * m + 0.1 / n
        flat = flat * m
    f = predict(flat.reshape(len(G), -1))
    P = fs.parts(G, f, bayes, ll.SHAPE, HMM, predict)
    return G, f, bayes, P, predict


def test_pair_types():
    assert list(fs.pair_types(HMM)) == ["ghmm-ghmm", "ghmm-hmm", "hmm-hmm"]
    assert len(fs.pair_types(HMM)["ghmm-hmm"]) == 6
    assert list(fs.pair_types([False, False])) == ["ghmm-ghmm"]


def test_ipf_margins(setup):
    G = setup[0]
    singles = [(i,) for i in range(5)]
    Q = fs.ipf(G, ll.SHAPE, singles + [(3, 4)])
    Qs, Gs = Q.reshape(-1, *ll.SHAPE), G.reshape(-1, *ll.SHAPE)
    for m in singles + [(3, 4)]:
        assert np.allclose(fs._msum(Qs, m, 5), fs._msum(Gs, m, 5), atol=1e-10)
    # the full table as a margin (two factors) is returned exactly, not summed over everything
    G2 = G.reshape(-1, 108, 4)[:, 0, :]
    G2 = G2 / G2.sum(1, keepdims=True)
    assert np.allclose(fs.ipf(G2, (2, 2), [(0,), (1,), (0, 1)]), G2)


def test_bayes_fit_is_one(setup):
    G, f, bayes, P, _ = setup
    fit, refs = fs.references(P, f, bayes)
    # Bayes lies in the span of the parts (up to higher orders); the pair types overlap a little,
    # so its own coefficients are near, not at, 1
    for k, c in refs["bayes_fit"]["coefficients"].items():
        assert 0.6 < c < 1.2, (k, c)
    assert refs["bayes_fit"]["resid"] < 0.01 * refs["gap"]
    assert max(abs(x) for i, r in enumerate(refs["correlations"]) for j, x in enumerate(r) if i != j) < 0.4
    # KL is half the squared Fisher length of the whole step (to second order)
    assert refs["half_sq_norm"]["bayes"] == pytest.approx(refs["gap"], rel=0.1)
    assert np.allclose(np.diag(refs["correlations"]), 1)


def test_recovers_known_coefficients(setup):
    G, f, bayes, P, _ = setup
    fit, _ = fs.references(P, f, bayes)
    true = {"first order": 0.3, "ghmm-ghmm": 0.8, "ghmm-hmm": 0.4, "hmm-hmm": 0.0}
    logits = np.log(f) + sum(c * P[k] for k, c in true.items())
    logm = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    rows = fs.model_rows(fit, P["bayes"], f, bayes, logm, step=7, member=0)
    got = {r["target"]: r["value"] for r in rows}
    for k, c in true.items():
        assert got[f"c:{k}"] == pytest.approx(c, abs=1e-6)
    assert got["resid"] < 1e-12
    # the model at f: all zero; the model at Bayes: phi = 1 exactly in the metric
    rows0 = {r["target"]: r["value"] for r in fs.model_rows(fit, P["bayes"], f, bayes, np.log(f), 0, 0)}
    assert all(abs(rows0[f"c:{k}"]) < 1e-9 for k in true)
    rowsb = {r["target"]: r["value"] for r in fs.model_rows(fit, P["bayes"], f, bayes, np.log(bayes), 0, 0)}
    assert rowsb["phi"] == pytest.approx(1.0, abs=1e-9)
    assert all(rowsb[f"frac:{k}"] == pytest.approx(1.0, abs=1e-9) for k in true)
    assert rowsb["kl_model"] == pytest.approx(0.0, abs=1e-12)
