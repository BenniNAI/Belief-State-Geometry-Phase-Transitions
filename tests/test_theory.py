import copy

import numpy as np
import pytest
import torch

from bsg.analysis import reference_summary
from bsg.beliefs import TorchProcess, make_eval_set
from bsg.config import load_config
from bsg.processes import build_process
from bsg.theory import compute, kl_stable, local_slopes, run_grid, set_factor_params, spectrum


def _spec(eps, x=0.05, alpha=0.85):
    spec = copy.deepcopy(load_config("configs/noise_scaling.yaml")["process"])
    spec = set_factor_params(spec, x, alpha)
    spec["noise"] = eps
    return spec


def test_zero_noise_is_exactly_factored():
    res = compute(_spec(0.0), 8, True, n_seq=4000, chunk=2000)
    r = res["row"]
    assert abs(r["dL_tok"]) < 1e-12
    assert float(res["C"].abs().max()) < 1e-12
    assert r["s1"] < 1e-6  # sqrt of a ~1e-16 rounding eigenvalue


@pytest.mark.parametrize("bos", [True, False])
def test_dL_matches_reference_summary(bos):
    spec = _spec(0.1)
    tp = TorchProcess(build_process(spec), "cpu")
    ev = make_eval_set(tp, 1500, 8, bos, seed=7)
    want = reference_summary(ev)["factored"]["mean"]
    # one chunk with the same seed reproduces the eval set's sequences exactly
    r = compute(spec, 8, bos, n_seq=1500, chunk=1500, seed=7)["row"]
    assert r["dL_tok"] == pytest.approx(want, rel=1e-8)
    assert r["dL_seq"] == pytest.approx(8 * want, rel=1e-8)


def test_fisher_trace_tends_to_twice_gap():
    rows, _ = run_grid(_spec(0.0), [1e-3, 0.03, 0.3], 8, True, n_seq=6000, chunk=3000, quiet=True)
    ratios = [r["Cchi_over_2dL"] for r in rows]
    assert abs(ratios[0] - 1) < 0.05
    assert abs(ratios[0] - 1) < abs(ratios[-1] - 1)


def test_common_random_numbers_and_target_rse():
    a = compute(_spec(0.05), 8, True, n_seq=3000, chunk=1000, seed=3)["row"]
    b = compute(_spec(0.05), 8, True, n_seq=3000, chunk=1000, seed=3)["row"]
    assert a["dL_tok"] == b["dL_tok"]
    c = compute(_spec(0.05), 8, True, n_seq=1000, chunk=1000, seed=3, target_rse=0.03, max_seq=50_000)["row"]
    assert c["dL_tok_se"] / c["dL_tok"] < 0.03 or c["n_seq"] == 50_000


def test_kl_stable_and_spectrum():
    g = torch.Generator().manual_seed(0)
    p = torch.rand(50, 6, generator=g, dtype=torch.float64)
    p /= p.sum(-1, keepdim=True)
    q = torch.rand(50, 6, generator=g, dtype=torch.float64)
    q /= q.sum(-1, keepdim=True)
    naive = (p * (p.log() - q.log())).sum(-1)
    assert torch.allclose(kl_stable(p, q), naive, atol=1e-13)
    sp = spectrum(torch.diag(torch.tensor([4.0, 1.0, 0.0], dtype=torch.float64)))
    assert sp["s1"] == pytest.approx(2.0)
    assert sp["pr"] == pytest.approx(25 / 17)
    assert sp["n_modes95"] == 2
    x = np.logspace(-3, 0, 7)
    assert np.allclose(local_slopes(x, 3 * x ** 2), 2.0)
