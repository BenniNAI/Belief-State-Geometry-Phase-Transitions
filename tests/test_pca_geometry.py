import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper5_pca_geometry as pg  # noqa: E402
from bsg.config import load_config  # noqa: E402
from bsg.train import run  # noqa: E402

TINY = ["train.steps=20", "train.n_seeds=2", "data.batch_size=16", "eval.n_sequences=96",
        "eval.probe_rows=500", "eval.dense_until=2", "eval.per_decade=4", "eval.snapshot_points=50",
        "eval.save_weights=true", "eval.save_weights_per_decade=1", "device=cpu", "train.grad_accum=1",
        "model.d_model=32", "model.d_mlp=64", "model.n_heads=2", "model.n_layers=2", "train.log_every=10"]


def test_cev_and_n95():
    lam = np.array([5.0, 3.0, 1.5, 0.5])
    c = pg.cev(lam)
    assert c[0] == 0 and np.isclose(c[-1], 1) and np.all(np.diff(c) >= 0)
    assert pg.n_for(lam, 0.95) == 3  # 0.95 reached exactly at k = 3
    assert pg.n_for(lam, 0.5) == 1
    assert pg.n_for(np.array([1.0, 0, 0])) == 1


@pytest.mark.parametrize("name", ["paper5_noise", "factored_noise"])
def test_pca_geometry_end_to_end(name, tmp_path):
    cfg = load_config(f"configs/{name}.yaml", TINY)
    out = run(cfg, tmp_path / name, quiet=True)
    assert list((out / "checkpoints").glob("step_*.pt"))
    pg.main([str(out), "--device", "cpu", "--quiet", "--no-export", "--points", "100", "--gif", "--frames", "5"])
    from PIL import Image
    with Image.open(out / pg.GIF) as gif:
        assert 2 <= gif.n_frames <= 6
        n_frames, size = gif.n_frames, gif.size
    strip = int(pg.KL_STRIP_IN * 72) if name == "paper5_noise" else 0  # (f) only for 3 Mess3 + 2 Bloch
    run_cfg = yaml.safe_load(open(out / "config.yaml"))
    assert size[1] == int(pg.gif_size(run_cfg, True)[1] * 72) + strip
    # --add-kl finds the same frame steps from metrics.csv, and replaces a strip instead of adding a second
    pg.main([str(out), "--add-kl", "--frames", "5"])
    with Image.open(out / pg.GIF) as gif:
        assert (gif.n_frames, gif.size) == (n_frames, size)
    sp = np.load(out / pg.SPECTRA)
    n_ck = len(list((out / "checkpoints").glob("step_*.pt")))
    assert sp["lam"].shape == (n_ck, 2, 32)
    assert list(sp["steps"]) == sorted(sp["steps"]) and sp["steps"][-1] == 20
    assert np.all(sp["lam"] >= 0) and np.all(np.diff(sp["lam"], axis=2) <= 1e-9)
    # factored representation: ~2 dims per 3-dim factor; joint at least as many
    K = len(yaml.safe_load(open(out / "config.yaml"))["process"]["factors"])
    assert pg.n_for(sp["theory_factored"]) <= 2 * K <= pg.n_for(sp["theory_joint"]) + K
    pts = np.load(out / pg.POINTS)
    assert pts["r2"].shape == (2, K) and pts["pred0"].shape == (2, 100, 3)
    assert pts["vary_r2"].shape == (2, K) and pts["vary0"].shape == (2, 100, 3)
    assert np.all(np.isfinite(pts["vary_r2"])) and np.all(pts["vary_n95"] >= 1)
    vo = np.load(out / pg.VARY)  # vary-one at every weight checkpoint
    assert list(vo["steps"]) == list(sp["steps"]) and vo["r2"].shape == (n_ck, 2, K)
    assert str(vo["source"]) == "snapshot"  # rebuilt eval set matches training's (same device)
    assert vo["pred0"].shape == (n_ck, 2, len(vo["rows"]), 3) and vo["true0"].shape == (len(vo["rows"]), 3)
    np.testing.assert_allclose(vo["r2"][-1], pts["vary_r2"], atol=1e-6)  # same fits as panel (a)
    assert vo["n95_within"].shape == (n_ck, 2, K) and np.all(vo["n95_within"] >= 1)
    assert vo["theory_joint_n95"].shape == vo["theory_factored_within"].shape == (K,)  # added by main
    assert (out / pg.FIGURE).stat().st_size > 10_000


def test_vary_one_theory_references():
    """Exact beliefs at eps = 0: varying one factor moves only its own 2-dim belief (factored 2 / 2);
    the joint belief's direction depends on the other factors (pooled > within)."""
    import torch
    cfg = load_config("configs/paper5_noise.yaml", ["process.noise=0.0"])
    th = pg.vary_one_theory(cfg, 16, 8, torch.device("cpu"), 0)
    assert np.all(th["factored_n95"] == 2) and np.all(th["factored_within"] == 2)
    assert np.all(th["joint_n95"] > th["joint_within"]) and np.all(th["joint_within"] >= 2)


@pytest.mark.parametrize("turning", [False, True])
def test_vary_one_within_vs_pooled(turning, monkeypatch):
    """A factor living in a 2D plane that turns with the other factors' configuration: pooled n95
    large, within one configuration 2. A fixed plane: 2 for both."""
    import torch
    cfg = load_config("configs/paper5_noise.yaml", [])
    n_conf, n_rep, D = 24, 32, 40
    g = torch.Generator().manual_seed(1)
    planes = torch.linalg.qr(torch.randn(n_conf if turning else 1, D, 2, generator=g))[0]

    class Fake:
        E = 1

    def fake_activations(model, ev, rows, layers):
        n, L = ev.inputs.shape
        c = (torch.arange(n) // n_rep) % len(planes)  # configuration of each sequence
        z = torch.randn(n, L, 2, generator=g)  # the varied factor's 2 coordinates
        X = torch.einsum("ndk,nlk->nld", planes[c], z)
        return {layers[0]: X.reshape(1, n * L, D)}, None

    monkeypatch.setattr(pg, "activations", fake_activations, raising=False)
    bases, n95, within = pg.vary_one_bases(Fake(), cfg, "final", n_conf, n_rep, torch.device("cpu"), 0)
    assert bases[0].shape == (1, D, 2) and n95.shape == within.shape == (1, 5)
    assert np.all(within <= 2)
    assert np.all(n95 > 20) if turning else np.all(n95 <= 2)


def test_grid_from_docs(tmp_path):
    cfg = load_config("configs/factored_noise.yaml", TINY)
    out = run(cfg, tmp_path / "runs" / "a", quiet=True)
    docs = tmp_path / "docs" / "a"
    docs.mkdir(parents=True)
    for f in ["config.yaml", "done.json", "metrics.csv"]:
        (docs / f).write_bytes((out / f).read_bytes())
    pg.main([str(out), "--device", "cpu", "--quiet", "--docs", str(tmp_path / "docs")])
    assert (docs / pg.SPECTRA).exists() and (docs / pg.FIGURE).exists() and (docs / pg.VARY).exists()
    with np.load(docs / pg.VARY) as z:
        assert "theory_joint_within" in z.files
    assert (tmp_path / "docs" / pg.GRID).exists()
    pg.main(["--grid-only", "--gif", "--docs", str(tmp_path / "docs")])  # needs no run folders
    from PIL import Image
    with Image.open(tmp_path / "docs" / pg.GRID_GIF) as gif:
        assert gif.n_frames == 90


def test_add_kl_strip_refuses_other_frames(tmp_path):
    """A gif whose frames are not at the evaluation steps of metrics.csv must not get a KL strip."""
    import shutil

    from PIL import Image
    src = ROOT / "docs" / "5-factor" / "0.5"
    for f in ["config.yaml", "metrics.csv", pg.VARY]:
        shutil.copy2(src / f, tmp_path / f)
    frames = [Image.new("RGB", (871, 540), (i, 0, 0)) for i in (0, 120, 240)]
    frames[0].save(tmp_path / pg.GIF, save_all=True, append_images=frames[1:], duration=100)
    with pytest.raises(ValueError, match="not at the evaluation steps"):
        pg.add_kl_strip(tmp_path)


def test_log_time_durations():
    steps = [0, 1, 2, 3, 10, 100, 1000]
    d = pg.log_time_durations(steps, 100, 2500)
    assert len(d) == len(steps) and d[-1] == 2500
    # one decade gets the same playback time wherever it is: 10 -> 100 equals 100 -> 1000
    assert d[4] == d[5]
    assert d[1] + d[2] < d[4]  # 1 -> 3 is half a decade


def test_quantize_shared_keeps_static_pixels_steady():
    """A static gradient (like the step colorbar) next to changing content must keep its exact
    colours in every frame; a palette per frame would re-quantize it differently each time."""
    from PIL import Image

    rng = np.random.default_rng(0)
    grad = np.stack(np.meshgrid(np.linspace(0, 255, 200), np.arange(10)), -1)[..., 0]
    strip = np.stack([grad, 255 - grad, np.full_like(grad, 128)], -1).astype(np.uint8)
    images = []
    for t in range(6):
        a = np.full((60, 200, 3), 255, np.uint8)
        a[:10] = strip
        a[20:] = rng.integers(0, 256, (40, 200, 3)) // (t + 1) * (t + 1)  # different colours each frame
        images.append(Image.fromarray(a))
    frames = pg.quantize_shared(images)
    bars = [np.asarray(f.convert("RGB"))[:10] for f in frames]
    assert all(f.mode == "P" for f in frames)
    assert all(np.array_equal(b, bars[0]) for b in bars)
    assert np.abs(bars[0].astype(int) - strip).mean() < 12  # and still close to the true gradient


@pytest.mark.parametrize("eps", [0.0, 0.5])
def test_theory_spectra_in_paper_coordinates(eps):
    import torch

    from bsg.beliefs import TorchProcess, make_eval_set
    from bsg.processes import build_process
    cfg = load_config("configs/paper5_noise.yaml", [f"process.noise={eps}"])
    tp = TorchProcess(build_process(cfg["process"]), torch.device("cpu"))
    ev = make_eval_set(tp, 3000, 8, True, seed=1)
    n, L = ev.inputs.shape
    keep = (torch.arange(n * L) % L) != 0
    joint = ev.beliefs.reshape(n * L, -1)[keep].double()
    fac = [ev.probe_targets[f"factor{f}"].reshape(n * L, -1)[keep].double() for f in range(5)]
    maps = pg.paper_maps(cfg)
    assert [m is None for m in maps] == [True, True, True, False, False]
    b = fac[3] @ torch.tensor(maps[3])
    assert torch.allclose(b[:, 0], torch.full_like(b[:, 0], 1 / 3))  # paper code: (1, a, b) / 3
    th = pg.theory_spectra(cfg, joint, fac)
    # n95 depends on the coordinates, the rank of the factored representation (5 x 2) does not
    assert pg.n_for(th["factored"], 0.999999) == 10
    if eps == 0.0:
        assert pg.n_for(th["factored"]) == 10  # paper Fig. 2: "Factored (10 at 95% CEV)"
        assert pg.n_for(th["joint"]) > 120     # paper: 135; this repo's coordinates give ~94


def test_vary_one_inputs_vary_only_one_factor():
    import torch

    from bsg.processes import decode_token
    cfg = load_config("configs/paper5_noise.yaml", [])
    g = torch.Generator().manual_seed(0)
    inp = pg.vary_one_inputs(cfg, 3, n_conf=4, n_rep=6, device=torch.device("cpu"), generator=g)
    assert inp.shape == (24, 8) and bool((inp[:, 0] == 432).all())  # BOS
    vocab = [3, 3, 3, 4, 4]
    sub = np.array([[decode_token(int(x), vocab) for x in row[1:]] for row in inp])  # (24, 7, 5)
    sub = sub.reshape(4, 6, 7, 5)
    for f in range(5):
        same = (sub[:, :, :, f] == sub[:, :1, :, f]).all()
        assert same == (f != 3)  # only factor 3 varies within a configuration
