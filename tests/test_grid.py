"""bsg.grid on small hand-written run folders (no training, no torch needed)."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml

from bsg import grid
from bsg.plot import PANELS, load_run, plot_curves


def make_run(folder, n_factors=2, gap=1e-3, scale=1.0):
    """A run folder with the files the curve panels read. n_factors 0: no factor structure."""
    folder.mkdir(parents=True)
    pairs = [f"factor{i}|factor{j}" for i in range(n_factors) for j in range(i + 1, n_factors)]
    rows = []
    for step in (0, 1, 10, 100):
        for m in (0, 1):
            def add(metric, layer, target, value):
                rows.append([step, m, metric, layer, target, value])
            add("kl", "", "bayes", scale / (1 + step))
            add("kl", "", "factored", scale / (2 + step))
            for layer in ("0", "1", "concat"):
                add("r2", layer, "belief", 0.5)
                if n_factors:
                    add("r2", layer, "factors", 0.9)
                add("n95", layer, "", 10)
            for p in pairs:
                add("overlap", "1", p, 0.1)
    with open(folder / "metrics.csv", "w", newline="") as f:
        csv.writer(f).writerows([["step", "member", "metric", "layer", "target", "value"], *rows])
    json.dump({"bayes": {"mean": 0.0}, "factored": {"mean": gap}}, open(folder / "reference.json", "w"))
    json.dump({"structure": {"type": "product" if n_factors else "single"}}, open(folder / "process.json", "w"))
    yaml.safe_dump({"name": folder.name}, open(folder / "config.yaml", "w"))
    return folder


def save_image(path, w=60, h=40):
    plt.imsave(path, np.zeros((h, w, 3)))


@pytest.fixture
def drawn(monkeypatch):
    """Figures handed to grid._save, kept open for inspection."""
    figs = []
    save = grid._save

    def keep(fig, out, dpi):
        figs.append(fig)
        return save(fig, out, dpi)
    monkeypatch.setattr(grid, "_save", keep)
    return figs


def titles(fig):
    return [a.get_title() for a in fig.axes if a.get_title()]


def test_find_runs_natural_order_and_labels(tmp_path):
    for name in ("b10", "b2", "b1.5", "b1.25"):
        make_run(tmp_path / "s" / name)
    (tmp_path / "s" / "grids").mkdir()
    runs = grid.find_runs(tmp_path)
    assert grid.run_labels(runs) == ["b1.25", "b1.5", "b2", "b10"]
    assert grid.find_runs([tmp_path, runs[0]]) == runs  # no duplicates
    assert grid.run_labels(runs[:1]) == ["b1.25"]
    with pytest.raises(FileNotFoundError):
        grid.find_runs(tmp_path / "nothing")


def test_all_grids_written_and_runs_without_data_left_out(tmp_path, drawn, capsys):
    a, b, c = (make_run(tmp_path / n, k) for n, k in (("a", 2), ("b", 3), ("c", 0)))
    plot_curves(a)
    save_image(a / "layers_belief_step10.png")
    save_image(b / "layers_belief_step7.png")
    written = grid.make_grids(tmp_path)
    assert {p.name for p in written} == {f"{k}.png" for k in [*PANELS, "layers_belief"]}  # not curves
    assert all(p.parent == tmp_path / "grids" and p.exists() for p in written)
    by_kind = dict(zip([p.stem for p in written], drawn))
    assert titles(by_kind["loss"]) == ["a", "b", "c"]
    assert titles(by_kind["overlap"]) == ["a", "b"]
    out = capsys.readouterr().out
    assert "overlap: left out 1 run(s) without it: c" in out
    assert "layers_belief: left out 1 run(s) without it: c" in out


def test_same_colour_for_a_curve_in_every_run(tmp_path, drawn):
    runs = [make_run(tmp_path / n, k) for n, k in (("a", 3), ("b", 5))]
    grid.grid_panels(runs, "overlap", tmp_path / "o.png")
    # factor1|factor2 is the 3rd pair of 3 factors but the 5th of 5
    cols = [{ln.get_label(): ln.get_color() for ln in ax.get_lines()}["factor1|factor2"] for ax in drawn[0].axes]
    assert cols[0] == cols[1]


def test_zero_reference_does_not_stretch_the_axis(tmp_path, drawn):
    runs = [make_run(tmp_path / "eps0", gap=1e-17), make_run(tmp_path / "eps1", gap=1e-3, scale=10)]
    grid.grid_panels(runs, "loss", tmp_path / "l.png")
    axs = drawn[0].axes
    assert 1e-4 < axs[0].get_ylim()[0] < 1e-3 and axs[0].get_ylim() == axs[1].get_ylim()
    assert [t.get_text() for t in axs[0].texts] == ["not drawn (KL = 0): factored"] and not axs[1].texts
    grid.grid_panels(runs, "loss", tmp_path / "l.png", free_y=True)
    axs = drawn[1].axes
    assert axs[0].get_ylim() != axs[1].get_ylim()


def test_images_use_latest_step(tmp_path):
    run = make_run(tmp_path / "a")
    for s in (9, 100, 20):
        save_image(run / f"layers_belief_step{s}.png")
    assert grid.figures(run)["layers_belief"].name == "layers_belief_step100.png"
    assert grid.grid_images([run], "no_such_figure", tmp_path / "x.png") is None


def test_images_are_tiled_pixel_for_pixel(tmp_path):
    rng = np.random.default_rng(0)
    runs, ims = [], []
    for name, h in (("a", 90), ("b", 80), ("c", 90)):
        runs.append(make_run(tmp_path / name))
        ims.append(rng.integers(0, 255, (h, 150, 3), dtype=np.uint8))
        plt.imsave(runs[-1] / "fig.png", ims[-1])
    out = (plt.imread(grid.grid_images(runs, "fig", tmp_path / "g.png", ncols=2))[..., :3] * 255).round().astype(np.uint8)
    assert out.shape[1] == 300
    for im, x in zip(ims, (0, 150, 0)):
        h = im.shape[0]
        assert any((out[y:y + h, x:x + 150] == im).all() for y in range(out.shape[0] - h + 1))


def test_bad_requests(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    with pytest.raises(ValueError, match="available"):
        grid.make_grids(tmp_path, ["los"])
    with pytest.raises(ValueError, match="--out"):
        grid.make_grids([a, b], ["loss"])


def test_command_line(tmp_path, capsys):
    make_run(tmp_path / "a")
    grid.main(["--list", str(tmp_path)])
    assert capsys.readouterr().out.split() == list(PANELS)
    grid.main(["probes", str(tmp_path), "--target", "belief"])
    assert (tmp_path / "grids" / "probes_belief.png").exists()


def test_panels_match_structure(tmp_path):
    d = load_run(make_run(tmp_path / "c", 0))
    assert PANELS["overlap"][1](d) == [] and PANELS["dimension"][1](d) == ["0", "1"]
