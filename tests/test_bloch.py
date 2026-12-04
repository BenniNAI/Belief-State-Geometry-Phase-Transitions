"""Bloch Walk factor and the 5-factor process of Shai et al. (2026), App. C."""
import numpy as np
import pytest
import torch

import bsg.beliefs as B
from bsg.beliefs import TorchProcess, make_eval_set
from bsg.analysis import reference_summary
from bsg.config import load_config
from bsg.processes import bloch_walk, build_process, decode_token, mess3, noisy_channel, product


def paper_bloch(alpha, beta):
    """Matrices exactly as printed in App. C.1 (tau = pi = e_1)."""
    g2 = 1 / (4 * (alpha ** 2 + beta ** 2))
    c, m, o = 0.25, (alpha ** 2 - beta ** 2) * g2, 2 * alpha * beta * g2
    return np.array([
        [[c, 0, o], [0, m, 0], [o, 0, c]],
        [[c, 0, -o], [0, m, 0], [-o, 0, c]],
        [[c, o, 0], [o, c, 0], [0, 0, m]],
        [[c, -o, 0], [-o, c, 0], [0, 0, m]],
    ])


def seq_prob(T, eta0, tau, xs):
    v = eta0
    for x in xs:
        v = v @ T[x]
    return float(v @ tau)


@pytest.mark.parametrize("ab", [(1.0, 3.0), (1.0, 2.0), (0.7, 0.4)])
def test_bloch_walk_sequence_probabilities_match_paper(ab):
    p = bloch_walk(*ab)
    p.check()
    assert not p.is_hmm
    assert np.allclose(p.eta0 @ p.T_net, p.eta0)
    Tp, e1 = paper_bloch(*ab), np.array([1.0, 0, 0])
    rng = np.random.default_rng(0)
    for _ in range(50):
        xs = rng.integers(0, 4, size=rng.integers(1, 7))
        assert np.isclose(seq_prob(p.T, p.eta0, np.ones(3), xs), seq_prob(Tp, e1, e1, xs), atol=1e-14)
    # stationary tokens are uniform
    assert np.allclose(p.eta0 @ p.T.sum(-1).T, 0.25)


def test_bloch_walk_sampler_frequencies():
    tp = TorchProcess(bloch_walk(1.0, 3.0))
    toks = tp.sample(200_000, 3, generator=torch.Generator().manual_seed(0))
    Tp, e1 = paper_bloch(1.0, 3.0), np.array([1.0, 0, 0])
    idx = (toks[:, 0] * 16 + toks[:, 1] * 4 + toks[:, 2]).numpy()
    freq = np.bincount(idx, minlength=64) / len(idx)
    exact = np.array([seq_prob(Tp, e1, e1, [a, b, c]) for a in range(4) for b in range(4) for c in range(4)])
    assert np.abs(freq - exact).max() < 4e-3


def small_noisy_mixed(eps=0.3):
    return noisy_channel(product([mess3(0.05, 0.85), bloch_walk(1.0, 3.0)]), eps)


@pytest.mark.parametrize("eps", [0.0, 0.3])
def test_factored_sampler_matches_joint_sampler(eps, monkeypatch):
    """Factor-wise sampling + channel corruption has the same pair statistics as the exact
    joint (Eq. 33) predictive-vector sampler."""
    proc = small_noisy_mixed(eps) if eps else product([mess3(0.05, 0.85), bloch_walk(1.0, 3.0)])
    joint = TorchProcess(proc)
    assert joint.factor_tps is None  # small: joint sampler
    monkeypatch.setattr(B, "FACTORED_SAMPLING_MIN", 0)
    fac = TorchProcess(proc)
    assert fac.factor_tps is not None
    n, V = 300_000, proc.vocab_size
    a = joint.sample(n, 2, generator=torch.Generator().manual_seed(1))
    b = fac.sample(n, 2, generator=torch.Generator().manual_seed(2))
    fa = np.bincount((a[:, 0] * V + a[:, 1]).numpy(), minlength=V * V) / n
    fb = np.bincount((b[:, 0] * V + b[:, 1]).numpy(), minlength=V * V) / n
    exact = np.array([seq_prob(proc.T, proc.eta0, np.ones(proc.n_states), [x, y])
                      for x in range(V) for y in range(V)])
    assert np.abs(fa - exact).max() < 2e-3
    assert np.abs(fb - exact).max() < 2e-3


def test_noise_entangles_mixed_factors_and_marginals_are_factor_beliefs():
    proc = small_noisy_mixed(0.3)
    ev = make_eval_set(TorchProcess(proc), 2000, 6, bos=True, seed=0)
    refs = reference_summary(ev)
    assert refs["factored"]["mean"] > 1e-5
    clean = product([mess3(0.05, 0.85), bloch_walk(1.0, 3.0)])
    ev0 = make_eval_set(TorchProcess(clean), 2000, 6, bos=True, seed=0)
    assert reference_summary(ev0)["factored"]["mean"] < 1e-12
    # factor-1 marginal of the clean joint belief = Bloch belief filtered on its own sub-tokens
    tpb = TorchProcess(bloch_walk(1.0, 3.0))
    z = torch.tensor([[decode_token(int(x), [3, 4])[1] for x in row] for row in ev0.targets])
    own = tpb.filter(z)[:, :-1]
    assert torch.allclose(ev0.probe_targets["factor1"], own, atol=1e-10)


def test_paper5_sweep_cases():
    from bsg.sweep import expand
    jobs = expand("configs/sweeps/paper5_noise.yaml")
    assert len(jobs) == 2


@pytest.mark.parametrize("sweep, expected", [
    ("paper5_factors_plateau", {"3M": (27, 27), "5M": (243, 243), "1M+2B": (48, 27)}),
    ("paper5_factors_escape", {"2B": (16, 9), "1M+2B": (48, 27)}),
])
def test_paper5_factor_sweeps(sweep, expected):
    from bsg.sweep import expand
    jobs = expand(f"configs/sweeps/{sweep}.yaml")
    got = {}
    for j in jobs:
        p = build_process(j["process"])
        assert p.structure["noise"] == 0.5
        assert j["model"]["act"] == "relu" and j["model"]["init_std"] == 0.073
        got[j["sweep"]["tag"]] = (p.vocab_size, p.n_states)
    assert got == expected


@pytest.mark.parametrize("eps", [0.5, 0.02])
def test_paper5_config(eps):
    cfg = load_config("configs/paper5_noise.yaml", [f"process.noise={eps}"])
    proc = build_process(cfg["process"])
    assert proc.structure["noise"] == eps
    assert proc.vocab_size == 432 and proc.n_states == 243
    assert proc.structure["factor_dims"] == [3, 3, 3, 3, 3]
    assert proc.structure["factor_vocab"] == [3, 3, 3, 4, 4]
    tp = TorchProcess(proc)
    assert tp.factor_tps is not None
    toks = tp.sample(1000, 8, generator=torch.Generator().manual_seed(0))
    assert toks.min() >= 0 and toks.max() < 432
