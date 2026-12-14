"""scripts/paper5_noise_surprise.py: exact genuine/noise branches against the joint process (numpy only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paper5_noise_surprise as ns  # noqa: E402
from bsg.processes import build_process  # noqa: E402

FACTORS = [{"type": "mess3"}, {"type": "mess3", "x": 0.1, "alpha": 0.7}, {"type": "bloch_walk"}]
SPECS = {
    "uniform": {"type": "product", "factors": FACTORS, "noise": 0.3},
    "skewed": {"type": "product", "factors": FACTORS, "noise": 0.3, "noise_dist": {"type": "zipf", "s": 1.0}},
}


def joint(spec):
    """Joint noisy process and its clean version, as bsg builds them."""
    clean = dict(spec, noise=0.0)
    clean.pop("noise_dist", None)
    return build_process(spec), build_process(clean)


@pytest.fixture(scope="module", params=list(SPECS))
def case(request):
    spec = SPECS[request.param]
    ex = ns.Exact(spec)
    tokens, beliefs = ex.sample(60, 6, np.random.default_rng(1))
    return spec, ex, tokens, beliefs


def test_step_and_prediction_match_the_joint_process(case):
    spec, ex, tokens, beliefs = case
    noisy, _ = joint(spec)
    for t in range(tokens.shape[1]):
        eta, x = beliefs[:, t], tokens[:, t]
        ref = np.einsum("nd,nde->ne", eta, noisy.T[x])
        ref /= ref.sum(1, keepdims=True)
        assert np.abs(beliefs[:, t + 1] - ref).max() < 1e-12
        pred = eta @ noisy.T.sum(-1).T
        assert np.abs(ex.predict(ex.table(eta)) - pred).max() < 1e-12


def test_revision_is_the_smoothed_probability(case):
    """r + g_prev = P(token t-1 genuine | x_1..t), by enumerating the two readings of x_t-1 with the
    joint matrices: genuine a * eta T_clean[x_t-1] T'[x_t], noise b_x * eta T_net T'[x_t]."""
    spec, ex, tokens, beliefs = case
    noisy, clean = joint(spec)
    Tnet = clean.T.sum(0)
    t = 4  # beliefs after t tokens; x_t = tokens[:, t-1]
    eta2, x_prev, x_t = beliefs[:, t - 2], tokens[:, t - 2], tokens[:, t - 1]
    fact = ex.factored(tokens)
    T, sizes, checks = ns.row_quantities(ex, eta2, beliefs[:, t - 1], beliefs[:, t], x_prev, x_t, fact[:, t])
    ns.check(checks, 1e-12)
    A = ex.a * np.einsum("nd,nde,nef->nf", eta2, clean.T[x_prev], noisy.T[x_t]).sum(1)
    N = ex.b[x_prev] * np.einsum("nd,de,nef->nf", eta2, Tnet, noisy.T[x_t]).sum(1)
    assert np.abs(T["g_prev"][:, 0] + T["r"][:, 0] - A / (A + N)).max() < 1e-12
    n = np.arange(len(x_t))
    p_clean = (beliefs[:, t - 1] @ clean.T.sum(-1).T)[n, x_t]
    p_noisy = (beliefs[:, t - 1] @ noisy.T.sum(-1).T)[n, x_t]
    assert np.abs(T["g"][:, 0] - ex.a * p_clean / p_noisy).max() < 1e-12
    assert sizes["|shift|^2"].shape == sizes["|cov|^2"].shape == (len(eta2),)


def test_factored_filter_is_exact_for_one_step(case):
    spec, ex, tokens, beliefs = case
    fact = ex.factored(tokens)
    assert np.abs(fact[:, 1] - ex.product(beliefs[:, 1])).max() < 1e-12
    assert np.abs(fact[:, 0] - beliefs[:, 0]).max() < 1e-12
    T, _, _ = ns.row_quantities(ex, beliefs[:, 0], beliefs[:, 1], beliefs[:, 2], tokens[:, 0], tokens[:, 1],
                                ex.product(beliefs[:, 2]))
    assert np.abs(T["corr1"]).max() < 1e-10  # factored = product of exact marginals -> no correction


def test_order1_basis():
    shape = (3, 3, 4)
    B = ns.order1_basis(shape)
    assert B.shape == (36, 2 + 2 + 3)
    assert np.abs(B.T @ B - np.eye(7)).max() < 1e-12
    assert np.abs(B.sum(0)).max() < 1e-12
    # a sum of single-factor terms lies in its span (up to the constant)
    rng = np.random.default_rng(0)
    u = [rng.normal(size=n) for n in shape]
    L = (u[0][:, None, None] + u[1][None, :, None] + u[2][None, None, :]).ravel()
    L -= L.mean()
    assert np.abs(B @ (B.T @ L) - L).max() < 1e-12


def test_no_noise_means_nothing_to_revise():
    ex = ns.Exact({"type": "product", "factors": FACTORS, "noise": 0.0})
    tokens, beliefs = ex.sample(20, 4, np.random.default_rng(2))
    fact = ex.factored(tokens)
    T, sizes, _ = ns.row_quantities(ex, beliefs[:, 1], beliefs[:, 2], beliefs[:, 3], tokens[:, 1], tokens[:, 2],
                                    fact[:, 3])
    assert np.abs(T["g"] - 1).max() < 1e-12 and np.abs(T["r"]).max() < 1e-12
    assert np.abs(T["corr1"]).max() < 1e-10
