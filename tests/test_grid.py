"""bsg.grid on small hand-written run folders (no training, no torch needed)."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml

from bsg import grid
from bsg.plot import PANELS, load_run, plot_curves, plot_geometry, plot_layers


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
            if n_factors:  # eval.extras (bsg.extras)
                for t in ("frac:first order", "frac:ghmm-ghmm", "phi", "adj:first order", "adj:ghmm-ghmm", "adj:all pairs", "s"):
                    add("fisher_split", "", t, 0.1 * step ** 0.5)
                for t in ("frac:first order", "frac:ghmm-ghmm:0-1"):
                    add("fisher_pairs", "", t, 0.1 * step ** 0.5)
                for t in ("g/frac:proxy", "g/frac:resid", "g,g_prev/frac:resid"):
                    add("g_shortcut", "", t, 0.2)
                for layer in ("0", "1", "final_ln", "concat"):
                    add("r2", layer, "ls1", 0.6)
                    add("r2", layer, "g", 0.7)
                for t in ("ls2", "ls2:ghmm-ghmm", "ls1:f0"):
                    add("r2", "concat", t, 0.3)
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


def test_every_panel_has_axis_labels_and_a_key(tmp_path, drawn):
    runs = [make_run(tmp_path / f"r{i}", k) for i, k in enumerate((2, 3, 4, 5, 2, 3))]  # more than one row
    for kind in PANELS:
        grid.grid_panels(runs, kind, tmp_path / f"{kind}.png")
        fig = drawn[-1]
        axs = [a for a in fig.axes if a.get_title()]
        assert len(axs) == len(runs)
        boxes = []
        for a in axs:
            assert a.get_xlabel() and a.get_ylabel(), kind
            for axis in (a.xaxis, a.yaxis):
                assert any(t.label1.get_visible() and t.label1.get_text() for t in axis.get_major_ticks()), kind
            shown = {ln.get_label() for ln in a.get_lines() if not ln.get_label().startswith("_")}
            assert shown and {t.get_text() for t in a.get_legend().get_texts()} == shown, kind
            boxes.append(a.get_tightbbox())  # includes title, labels and key
        page = fig.bbox
        for i, b in enumerate(boxes):
            assert b.x0 >= page.x0 and b.y0 >= page.y0 and b.x1 <= page.x1 and b.y1 <= page.y1, kind
            assert not any(b.overlaps(o) for o in boxes[i + 1:]), kind


def test_tiled_geometry_figures_are_explained(tmp_path):
    run = make_run(tmp_path / "a")
    json.dump({"n_states": 3, "structure": {"type": "product", "factor_dims": [3, 3]}}, open(run / "process.json", "w"))
    assert "P(state 2)" in grid.image_key("layers_belief", [run])[0]
    assert "PC 1" in grid.image_key("layers_factors", [run])[0]
    assert "P(state 2)" in grid.image_key("geometry_factor1_concat", [run])[0]
    assert grid.image_key("fisher_split", [run]) == []


@pytest.mark.parametrize("k", [2, 3, 6])
def test_geometry_figures_have_axis_labels_and_colour_key(tmp_path, monkeypatch, request, k):
    run = make_run(tmp_path / "a")
    yaml.safe_dump({"name": "a", "data": {"ctx_len": 4}}, open(run / "config.yaml", "w"))
    (run / "snapshots").mkdir()
    true = np.random.default_rng(0).dirichlet(np.ones(k), 20)
    for s in (0, 100):
        np.savez(run / "snapshots" / f"step_{s}.npz", step=s, layers=["1", "concat"], rows=np.arange(20),
                 **{"true/belief": true, "pred/1/belief": true[None], "pred/concat/belief": true[None]})
    figs = []
    close = plt.close
    request.addfinalizer(lambda: [close(f) for f in figs])  # kept open for the checks below, closed after
    monkeypatch.setattr(plt, "close", figs.append)
    plot_layers(run)
    plot_geometry(run)
    for fig in figs:
        assert all(a.get_xlabel() and a.get_ylabel() for a in fig.axes)
        assert "colour" in fig.get_supxlabel()


# height of the point cloud relative to its width; in small steps near 1, where an automatic layout only
# failed for some values
@pytest.mark.parametrize("stretch", [0.3, 0.6, *np.round(np.arange(0.9, 1.3, 0.02), 2), 2.0, 3.0])
def test_geometry_figure_titles_do_not_overlap(tmp_path, monkeypatch, request, stretch):
    run = make_run(tmp_path / "a")
    yaml.safe_dump({"name": "a" * 20, "data": {"ctx_len": 4}}, open(run / "config.yaml", "w"))
    (run / "snapshots").mkdir()
    true = np.zeros((40, 6))
    true[:20, 0], true[20:, 1] = np.linspace(-1, 1, 20), np.linspace(-1, 1, 20) * stretch
    np.savez(run / "snapshots" / "step_100.npz", step=100, layers=["1", "concat"], rows=np.arange(40),
             **{"true/belief": true, "pred/1/belief": true[None], "pred/concat/belief": true[None]})
    figs = []
    close = plt.close
    request.addfinalizer(lambda: [close(f) for f in figs])  # kept open for the checks below, closed after
    monkeypatch.setattr(plt, "close", figs.append)
    # save at the figure's own dpi, so that sizes read afterwards are those of the saved picture
    savefig = plt.Figure.savefig
    monkeypatch.setattr(plt.Figure, "savefig", lambda self, path, dpi=None: savefig(self, path, dpi=self.dpi))
    monkeypatch.setattr("bsg.plot._project", lambda true, pred, pos: (true[:, :2], pred[:, :2], pos, True))
    plot_layers(run)
    plot_geometry(run)
    for fig in figs:  # measured as saved: another draw would let an automatic layout settle first
        boxes = [a.get_tightbbox() for a in fig.axes] + [fig._suptitle.get_window_extent(), fig._supxlabel.get_window_extent()]
        gap = 0.03 * fig.dpi  # at least 0.03 inches between any two
        for i, b in enumerate(boxes):
            assert not any(b.padded(gap).overlaps(o) for o in boxes[i + 1:])
            assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.x1 and b.y1 <= fig.bbox.y1
        box = fig.axes[0].get_window_extent()
        assert box.height / box.width == pytest.approx(stretch, rel=0.01)  # equal scale on both axes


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


def test_headings_of_tiled_figures_fit_their_tile():
    import matplotlib.pyplot as plt

    from bsg.grid import fit_headings

    short = ["2 Bloch (α=1, β=3), ε = 0.5"]
    long = "3 Mess3 (x=0.15, α=0.6) + 2 Bloch (α=1, β=3), ε = 0.5, skewed noise, lr 0.000125"
    assert fit_headings(short, 500) == (short, 10)
    fig = plt.figure(dpi=288)
    for width in (240, 120):  # points
        labels, size = fit_headings(short + [long], width)
        assert labels[1] == long.replace(", ε", "\nε")
        for label in labels:  # as drawn, up to a few pixels of hinting
            box = fig.text(0, 0, label, fontsize=size, weight="bold").get_window_extent()
            assert box.width * 72 / 288 <= width * 1.02
    plt.close(fig)
