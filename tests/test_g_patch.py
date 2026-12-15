"""The patching script's edit, its controls, and its plot/summary from a CSV (no torch needed)."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import paper5_g_patch as gp  # noqa: E402


def _setup(seed=0, E=2, B=3, L=5, D=6):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(E, B, L, D))
    w, v, u = rng.normal(size=(E, D)), rng.normal(size=(E, D)), rng.normal(size=(E, D))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    c = rng.normal(size=E)
    y = rng.random((B, L))
    mask = np.zeros((B, L))
    mask[:, 2:] = 1.0
    return h, w, c, v, y, mask, u


def test_edit_makes_the_probe_read_the_target_on_the_mask_only():
    h, w, c, v, y, mask, _ = _setup()
    h2 = gp.edit_stream(h, w, c, v, y, mask)
    read = (h2 * w[:, None, None, :]).sum(-1) + c[:, None, None]
    on = mask.astype(bool)
    assert np.allclose(read[:, on], np.broadcast_to(y, read.shape)[:, on])
    assert np.array_equal(h2[:, ~on], h[:, ~on])
    # the change is along v
    dh = (h2 - h)[:, on]
    for e in range(h.shape[0]):
        cross = dh[e] - np.outer(dh[e] @ v[e] / (v[e] @ v[e]), v[e])
        assert np.abs(cross).max() < 1e-12


def test_random_control_has_the_same_size_along_u():
    h, w, c, v, y, mask, u = _setup(1)
    exact = gp.edit_stream(h, w, c, v, y, mask) - h
    rand = gp.edit_stream(h, w, c, v, y, mask, u) - h
    assert np.allclose(np.linalg.norm(exact, axis=-1), np.linalg.norm(rand, axis=-1))
    on = mask.astype(bool)
    for e in range(h.shape[0]):
        d = rand[e][on]
        assert np.abs(d - np.outer(d @ u[e], u[e])).max() < 1e-12


def test_pattern_direction_of_a_clean_signal_is_its_embedding():
    """If y is written along a direction a plus noise in other directions, S w points along a,
    the probe filter w need not."""
    rng = np.random.default_rng(2)
    N, D = 4000, 5
    a = np.array([1.0, 0, 0, 0, 0])
    y = rng.random(N)
    X = np.outer(y, a + 0.0) + rng.normal(size=(N, D)) * np.array([0.05, 1, 1, 1, 1])
    X[:, 1] += 3 * X[:, 0]  # a correlated distractor: the filter must cancel it, the pattern not
    Xc = X - X.mean(0)
    w = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)[0]
    Sw = Xc.T @ (Xc @ w) / N
    emb = np.array([1.0, 3.0, 0, 0, 0])  # how y enters X after the mixing
    cos = lambda p, q: abs(p @ q) / np.linalg.norm(p) / np.linalg.norm(q)
    assert cos(Sw, emb) > 0.99 > cos(w, emb)


def test_shuffle_keeps_the_values_on_the_mask_and_leaves_the_rest():
    _, _, _, _, y, mask, _ = _setup(3)
    s = gp.shuffle_masked(y, mask, np.random.default_rng(0))
    on = mask.astype(bool)
    assert np.allclose(np.sort(s[on]), np.sort(y[on])) and not np.allclose(s[on], y[on])
    assert np.array_equal(s[~on], y[~on])


def _fake_csv(run: Path):
    names = ["first order", "ghmm-ghmm"]
    rows = []
    for step in [0, 100, 1000, 10000]:
        for m in range(2):
            base = {"first order": min(1, step / 20000), "ghmm-ghmm": min(1, step / 2000)}
            for k in names:
                rows.append(dict(step=step, member=m, var="-", layer="-", mode="-", direction="-", edit="none",
                                 target=f"frac:{k}", value=base[k]))
            rows.append(dict(step=step, member=m, var="-", layer="-", mode="-", direction="-", edit="none",
                             target="kl_model", value=1e-2 / (1 + step)))
            for l in ["0", "1", "2"]:
                rows.append(dict(step=step, member=m, var="g", layer=l, mode="-", direction="-", edit="-",
                                 target="probe_r2", value=0.5))
                for edit in gp.EDITS:
                    for mode in gp.MODES:
                        gain = 0.3 if (edit == "exact" and step == 1000 and l == "1") else 0.0
                        for k in names:
                            rows.append(dict(step=step, member=m, var="g", layer=l, mode=mode, direction="pattern",
                                             edit=edit, target=f"frac:{k}", value=base[k] + gain))
                        rows.append(dict(step=step, member=m, var="g", layer=l, mode=mode, direction="pattern",
                                         edit=edit, target="kl_model", value=1e-2 / (1 + step) * (1 - gain)))
    with open(run / "g_patch.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=gp.FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_plot_and_summary_from_csv(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _fake_csv(run)
    paths = gp.draw(run)
    assert sorted(p.name for p in paths) == ["g_patch_all.png", "g_patch_here.png"]
    s = gp.summary(run)
    best = s["g"]["all"]["pattern"]["exact"]["1"]["ghmm-ghmm"]
    assert best["largest gain"] == 0.3 and best["at step"] == 1000
    assert s["g"]["all"]["pattern"]["shuffled"]["1"]["ghmm-ghmm"]["largest gain"] == 0.0
    assert {p.name for p in gp.outputs(run)} == {"g_patch.csv", "g_patch_summary.json", "g_patch_all.png",
                                                 "g_patch_here.png"}


def test_study_table_from_csv(tmp_path):
    run = tmp_path / "a" / "run"
    run.mkdir(parents=True)
    _fake_csv(run)
    with open(tmp_path / "kl_crossings.csv", "w", encoding="utf-8") as fh:
        fh.write("run,t_last_token\na/run,123\n")
    out = gp.study_table(tmp_path)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["run"] == "a/run" and rows[0]["t_last_token"] == "123"
    r = rows[0]
    assert r["first_use"] == ""  # removing g never costs anything in the fake run
    assert float(r["exact_peak"]) == 0.3 and float(r["exact_pairs"]) == 0.3 and float(r["exact"]) == 0.0
    assert float(r["removed"]) == 0.0 and float(r["kl_removed"]) == 1.0
    assert r["here_over_all"] == "nan" and r["orthogonal_share"] == "nan"


def test_merge_rows_replaces_only_the_new_edits():
    base = dict(step=0, member=0, var="-", layer="-", mode="-", direction="-", edit="none", target="kl_model")
    old = [dict(base, value=1.0),
           dict(base, var="g", layer="1", edit="-", target="probe_r2", value=0.5),
           dict(base, var="g", layer="1", mode="all", direction="pattern", edit="mean", value=2.0),
           dict(base, var="g", layer="1", mode="all", direction="pattern", edit="random_mean", value=3.0)]
    new = [dict(base, value=9.0),  # recomputed baseline and probe: the old ones stay
           dict(base, var="g", layer="1", edit="-", target="probe_r2", value=9.0),
           dict(base, var="g", layer="1", mode="all", direction="pattern", edit="random_mean", value=4.0)]
    out = gp.merge_rows(old, new)
    got = {(r["edit"], r["target"]): r["value"] for r in out}
    assert len(out) == 4
    assert got == {("none", "kl_model"): 1.0, ("-", "probe_r2"): 0.5, ("mean", "kl_model"): 2.0,
                   ("random_mean", "kl_model"): 4.0}
    assert set(gp.RANDOM_EDITS) <= set(gp.EDITS) and set(gp.RANDOM_EDITS.values()) <= set(gp.EDITS)


def test_edit_takes_a_target_per_member():
    h, w, c, v, y, mask, _ = _setup(3)
    Y = np.stack([y, y + 1.0])  # (E, B, L)
    h2 = gp.edit_stream(h, w, c, v, Y, mask)
    read = (h2 * w[:, None, None, :]).sum(-1) + c[:, None, None]
    on = mask.astype(bool)
    assert np.allclose(read[0][on], y[on]) and np.allclose(read[1][on], y[on] + 1.0)
