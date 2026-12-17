"""bsg.exact helpers behind eval.extras (numpy), and bsg.extras in a tiny training run (torch)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bsg.exact import (MIN_T, Exact, FisherFit, anova_basis, centre, factored_beliefs, fit_from_sums,  # noqa: E402
                       order1_basis, pair_types, probe_targets, row_quantities)

SPEC = yaml.safe_load(open(ROOT / "docs" / "5-factor" / "escape" / "1M+2B" / "config.yaml"))["process"]


def eval_like(ex, n=60, L=6, bos=True, seed=0):
    """Inputs, targets and beliefs aligned as bsg.beliefs aligns the eval set (with BOS: input 0 is
    BOS, belief p = after the p tokens seen up to input p)."""
    tokens, beliefs = ex.sample(n, L, np.random.default_rng(seed))
    if bos:
        inputs = np.concatenate([np.full((n, 1), ex.V), tokens[:, :-1]], 1)
        return inputs, tokens, beliefs[:, :L]
    return tokens[:, :-1], tokens[:, 1:], beliefs[:, 1:L]


def test_anova_basis_spans_order1_and_pairs():
    ex = Exact(SPEC)
    B = anova_basis(ex.shape)
    O = order1_basis(ex.shape)
    assert np.allclose(B[1][0] @ B[1][0].T, O @ O.T)  # same order-1 subspace
    for k, (M, lab) in B.items():
        assert np.allclose(M.T @ M, np.eye(M.shape[1]))
        assert len(lab) == M.shape[1] and all(len(S) == k for S in lab)
    assert sum(M.shape[1] for M, _ in B.values()) == int(np.prod(ex.shape))


def test_factored_beliefs_alignment_and_probe_targets():
    ex = Exact(SPEC)
    for bos in (True, False):
        inputs, targets, beliefs = eval_like(ex, bos=bos)
        fact = factored_beliefs(ex, inputs, targets, bos)
        assert fact.shape == beliefs.shape
        # one exact step from the factored belief before p reproduces the BK belief at p
        n, L = inputs.shape
        p = L - 1
        assert np.allclose(fact[:, p], ex.product(ex.step(fact[:, p - 1], inputs[:, p])))
        seq = np.repeat(np.arange(n), L - MIN_T)
        pos = np.tile(np.arange(MIN_T, L), n)
        T, groups, checks = probe_targets(ex, beliefs, inputs, fact, seq, pos, noise=True, loglinear=True)
        assert max(checks.values()) < 1e-10
        Tr, _, _ = row_quantities(ex, beliefs[seq, pos - 2], beliefs[seq, pos - 1], beliefs[seq, pos],
                                  inputs[seq, pos - 1], inputs[seq, pos], fact[seq, pos])
        for k in ("g", "g_prev", "r", "shift", "corr1", "marg1"):
            assert np.allclose(T[k], Tr[k])
        assert T["ls1"].shape[1] == sum(s - 1 for s in ex.shape)
        assert set(groups) == {f"ls1:f{i}" for i in range(ex.K)} | {f"ls2:{k}" for k in pair_types(ex.hmm)}
        # marg1 = order-1 coordinates of log(product of the table's marginals) (pm1 of loglinear_probes)
        G = ex.table(beliefs[seq, pos]).reshape(-1, *ex.shape)
        prod = None
        for i in range(ex.K):
            m = G.sum(tuple(j + 1 for j in range(ex.K) if j != i))
            prod = m if prod is None else (prod[:, :, None] * m[:, None, :]).reshape(len(m), -1)
        B1 = anova_basis(ex.shape)[1][0]
        O = order1_basis(ex.shape)
        assert np.allclose(np.log(prod) @ O, T["marg1"])
        # ls1 and marg1 differ only by the order-1 part the pairs and higher orders leave
        assert np.allclose(np.log(G.reshape(len(G), -1)) @ B1, T["ls1"])
    with pytest.raises(ValueError):
        probe_targets(ex, beliefs, inputs, fact, np.array([0]), np.array([1]), True, True)


def test_fit_from_sums_is_the_fisher_fit():
    rng = np.random.default_rng(0)
    n, V = 400, 12
    f = rng.dirichlet(np.ones(V), n)
    dirs = {k: centre(rng.normal(size=(n, V)), f) for k in ("bayes", "a", "b", "c")}
    logm = np.log(f) + 0.3 * dirs["a"] - 0.2 * dirs["b"] + 0.05 * rng.normal(size=(n, V)) + rng.normal(size=(n, 1))
    names = list(dirs)
    U = np.stack([dirs[k] for k in names])
    gram = np.einsum("imv,jmv->ij", f[None] * U, U) / n
    x = logm - np.log(f)  # not centred: the streamed sums never centre delta
    h = np.einsum("imv,mv->i", f[None] * U, x) / n
    fx = (f * x).sum(1)
    dd = float(((f * x * x).sum(1) - fx ** 2).mean())
    idx = [1, 2, 3]
    c, beta, resid = fit_from_sums(gram, h, dd, idx, 0)
    fit = FisherFit(f, {k: dirs[k] for k in ("a", "b", "c")})
    c2, resid2 = fit.fit(centre(x, f))
    b2, _ = fit.fit(dirs["bayes"])
    assert np.allclose(c, [c2[k] for k in ("a", "b", "c")])
    assert np.allclose(beta, [b2[k] for k in ("a", "b", "c")])
    assert abs(resid - resid2) < 1e-12


# ---------------------------------------------------------------------------
# torch (GPU machine): extras in a tiny training run
# ---------------------------------------------------------------------------

TINY = ["train.steps=12", "train.n_seeds=2", "data.batch_size=16", "eval.n_sequences=96",
        "eval.probe_rows=600", "eval.dense_until=2", "eval.per_decade=2", "eval.snapshot_points=50",
        "device=cpu", "data.ctx_len=6", "model.d_model=32", "model.d_mlp=64", "model.n_heads=2",
        "model.d_head=16", "model.n_layers=2", "train.log_every=4", "eval.extras_fit_rows=300"]
ALL = ["fisher_split", "g_shortcut", "noise_probes", "loglinear_probes"]


def tiny_cfg(spec, extras=ALL):
    from bsg.config import load_config
    return load_config(None, TINY, extra={"name": "tiny_extras", "process": spec, "eval": {"extras": extras}})


def test_extras_in_training(tmp_path):
    torch = pytest.importorskip("torch")
    import csv
    import json

    from bsg.train import run
    out = run(tiny_cfg(SPEC), tmp_path / "run", quiet=True)
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    info = json.load(open(out / "extras.json"))
    assert not info["skipped"] and info["gap"] > 0
    steps = sorted({int(r["step"]) for r in rows})
    last = [r for r in rows if int(r["step"]) == steps[-1]]
    fs = {r["target"] for r in last if r["metric"] == "fisher_split"}
    assert {"frac:first order", "frac:ghmm-ghmm", "frac:ghmm-hmm", "phi", "resid", "step"} <= fs
    gs = {r["target"] for r in last if r["metric"] == "g_shortcut"}
    assert {"g/frac:proxy", "g/frac:resid", "g,g_prev/frac:proxy", "g,g_prev/frac:resid", "g/resid"} <= gs
    layers = {r["layer"] for r in last if r["metric"] == "r2" and r["target"] == "ls1"}
    assert layers == {"0", "1", "2", "final_ln", "concat"}
    for t in ("g", "g_prev", "r", "shift", "corr1", "marg1", "ls2", "ls1:f0", "ls2:ghmm-ghmm"):
        assert any(r["target"] == t and r["layer"] == "0" for r in last if r["metric"] == "r2"), t
    # every evaluation has them, not only the weight checkpoints
    assert {int(r["step"]) for r in rows if r["metric"] == "fisher_split"} == set(steps)

    # the streamed fit equals fisher_split's FisherFit on the same rows
    from bsg.analysis import evaluate
    from bsg.beliefs import TorchProcess, make_eval_set
    from bsg.exact import FisherFit, centre
    from bsg.extras import Extras
    from bsg.model import EnsembleTransformer, ModelConfig
    from bsg.processes import build_process
    cfg = yaml.safe_load(open(out / "config.yaml"))
    tp = TorchProcess(build_process(cfg["process"]), torch.device("cpu"))
    bos = bool(cfg["data"]["bos"])
    ev = make_eval_set(tp, cfg["eval"]["n_sequences"], cfg["data"]["ctx_len"], bos, seed=cfg["seed"] + 20_000)
    xt = Extras(ALL, cfg["process"], ev, probe_rows=600, seed=cfg["seed"], fit_rows=300)
    model = EnsembleTransformer(ModelConfig(**cfg["model"]), tp.V + int(bos), tp.V, cfg["data"]["ctx_len"], 2, seed=1)
    model.eval()
    got, _, _ = evaluate(model, ev, tp.proc.structure, 0, probe_rows=600, snapshot_points=10, seed=cfg["seed"],
                         extras=xt)
    with torch.no_grad():
        logp = torch.log_softmax(model(ev.inputs.unsqueeze(0).expand(2, -1, -1)).double(), -1)
    logp = logp.reshape(2, -1, tp.V)[:, xt.frows].numpy()
    f = xt.f.numpy()
    U = xt.W.numpy() / f[None]
    names = xt.fits["fisher_split"][2]
    fit = FisherFit(f, {k: U[xt.dnames.index(k)] for k in names})
    beta, _ = fit.fit(U[xt.bayes])
    for e in range(2):
        coef, resid = fit.fit(centre(logp[e] - np.log(f), f))
        mine = {r["target"]: r["value"] for r in got if r["metric"] == "fisher_split" and r["member"] == e}
        for k in names:
            assert abs(mine[f"frac:{k}"] - coef[k] / beta[k]) < 1e-6 * max(1, abs(coef[k] / beta[k]))
        assert abs(mine["resid"] - resid) < 1e-8 * max(1, resid)


def test_extras_without_noise_keep_the_loglinear_probes(tmp_path):
    pytest.importorskip("torch")
    import csv
    import json

    from bsg.train import run
    spec = dict(SPEC, noise=0.0)
    out = run(tiny_cfg(spec), tmp_path / "run", quiet=True)
    info = json.load(open(out / "extras.json"))
    assert set(info["skipped"]) == {"noise_probes", "g_shortcut", "fisher_split"}
    targets = {r["target"] for r in csv.DictReader(open(out / "metrics.csv")) if r["metric"] == "r2"}
    assert {"ls1", "ls2", "marg1"} <= targets and "g" not in targets
