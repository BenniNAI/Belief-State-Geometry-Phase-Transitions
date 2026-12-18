"""Extra order parameters measured at every evaluation during training (eval.extras), for uncoupled
product processes (optionally behind the noisy channel). Until now these were computed afterwards from
the few weight checkpoints by scripts/paper5_*.py; here they get the full time resolution of the
evaluation. Names for eval.extras:

  fisher_split      which parts of the step from `factored` to Bayes the model's output has taken
                    (scripts/paper5_fisher_split.py). metric fisher_split, targets frac:<part> (first
                    order, one per pair type), phi (single-direction projection on the whole step),
                    resid (1/2 |error orthogonal to all parts|^2) and step (1/2 |delta|^2). And the
                    fractions corrected for how much of the factored signal the model has
                    (bsg.exact.AdjustedFit): s (that share; 0 = uniform, 1 = all), adj:<part>,
                    adj:all pairs (0 = product of the exact marginals, 1 = Bayes), adj:resid.
                    adj:* are nan where s < 0.05
  fisher_pairs      the same split with one part per factor pair instead of per pair type, named
                    <type>:<p>-<q> (scripts/paper5_fisher_split.py, fisher_pairs). metric fisher_pairs,
                    targets frac:first order, frac:<type>:<p>-<q> and resid, and s and adj:* as
                    above. extras.json adds, per pair
                    type, the sum of the pairs' sizes and the size of their sum
  g_shortcut        the first-order part split into what E[r | g] (and E[r | g, g_prev]) gives and the
                    rest (scripts/paper5_g_shortcut.py). metric g_shortcut, targets <proxy>/frac:proxy,
                    <proxy>/frac:resid, <proxy>/resid with proxy g or g,g_prev. Needs noise.
  noise_probes      probe R^2 of g, logit_g, g_prev, r, logit_r, shift and corr1
                    (scripts/paper5_noise_surprise.py). Needs noise.
  loglinear_probes  probe R^2 of the log-linear coordinates ls1 and ls2 of the joint belief, marg1
                    (order 1 of log(product of the exact marginals)), and per factor ls1:f<i> and per
                    pair type ls2:<kind> (scripts/paper5_loglinear_probes.py)

Probes: metric r2 in metrics.csv, at every stage (0 = embeddings, k = after block k), final_ln (after
the final norm: what the unembedding reads) and concat (stages 0..n stacked), on the evaluation's
probe rows that have >= 2 tokens seen, with the same train/test split as the other probes.
Fits: on a fixed subset of rows with >= 2 tokens seen (eval.extras_fit_rows, at most
eval.extras_fit_cells / V of them), streamed over the evaluation's chunks as sums <u_i, delta> and
<delta, delta>, so no predictions are stored. The exact side (sizes of the parts, their correlations,
Bayes's own coefficients, eta^2 of r) goes to extras.json once at the start.
"""
from __future__ import annotations

import numpy as np
import torch

from .exact import (MIN_T, PAIRS, PROXIES, AdjustedFit, Exact, check, factored_beliefs, fit_from_sums, gram_matrix,
                    pair_split, pair_types, parts, probe_targets, shortcut_directions, signal_directions)

NAMES = ("fisher_split", "fisher_pairs", "g_shortcut", "noise_probes", "loglinear_probes")
FITS = ("fisher_split", "fisher_pairs", "g_shortcut")  # fits on the output


def probe_row_indices(total: int, R: int, seed: int, device) -> torch.Tensor:
    """The evaluation's probe rows (flat sequence * L + position), the same at every evaluation."""
    return torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:R].to(device)


class Extras:
    def __init__(self, names, spec: dict, ev, probe_rows: int = 50_000, test_frac: float = 0.2, seed: int = 0,
                 fit_rows: int = 20_000, fit_cells: float = 4e6, ridge: float = 1e-6):
        names = list(names or [])
        unknown = [k for k in names if k not in NAMES]
        if unknown:
            raise ValueError(f"unknown eval.extras {unknown}; known: {', '.join(NAMES)}")
        self.names, self.ridge = names, ridge
        ex = Exact(spec)  # raises for anything but an uncoupled product
        eps = float(spec.get("noise", 0.0) or 0.0)
        dev = ev.inputs.device
        n, L = ev.inputs.shape
        total = n * L
        self.L = L
        inputs = ev.inputs.cpu().numpy()
        beliefs = ev.beliefs.double().cpu().numpy()
        fact = factored_beliefs(ex, inputs, ev.targets.cpu().numpy(), ev.bos)
        self.info: dict = {"names": names, "checks": {}, "skipped": {}}
        if eps <= 0:
            for k in ("noise_probes", "g_shortcut"):
                if k in names:
                    self.info["skipped"][k] = "no noise: g, r and the shortcut split are not defined"

        # ---------------------------------------------------------------- probe targets
        noise_p = "noise_probes" in names and eps > 0
        loglin = "loglinear_probes" in names
        self.has_probes = noise_p or loglin
        if self.has_probes:
            R = min(probe_rows, total)
            rows = probe_row_indices(total, R, seed, "cpu").numpy()
            n_tr = max(1, int(R * (1 - test_frac)))
            ok = np.nonzero(rows % L >= MIN_T)[0]
            T, groups, checks = probe_targets(ex, beliefs, inputs, fact, rows[ok] // L, rows[ok] % L, noise_p, loglin)
            check(checks)
            self.info["checks"].update({f"probes: {k}": v for k, v in checks.items()})
            self.tnames = list(T)
            self.splits, off = {}, 0
            for k in self.tnames:
                self.splits[k] = slice(off, off + T[k].shape[1])
                off += T[k].shape[1]
            self.groups = {g: (t, self.splits[t].start + np.asarray(c, dtype=int)) for g, (t, c) in groups.items()}
            self.Y = torch.tensor(np.concatenate([T[k] for k in self.tnames], 1), dtype=torch.float64, device=dev)
            self.ok = torch.as_tensor(ok, device=dev)  # positions in the probe rows
            self.n_ok_tr = int((ok < n_tr).sum())
            self.info["probe_rows"] = {"train": self.n_ok_tr, "test": int(len(ok) - self.n_ok_tr)}

        # ---------------------------------------------------------------- fits on the output
        shortcut = "g_shortcut" in names and eps > 0
        self.has_fits = False
        if any(k in names for k in ("fisher_split", "fisher_pairs")) or shortcut:
            V = ev.refs["bayes"].shape[-1]
            cand = np.nonzero(np.arange(total) % L >= MIN_T)[0]
            m = int(min(fit_rows, fit_cells // V, len(cand)))
            frows = np.sort(np.random.default_rng(seed + 31).choice(cand, m, replace=False))
            fs, fp = frows // L, frows % L
            idx = torch.as_tensor(frows, device=ev.refs["bayes"].device)
            f = np.maximum(ev.refs["factored"].reshape(total, -1)[idx].double().cpu().numpy(), 1e-300)
            b = np.maximum(ev.refs["bayes"].reshape(total, -1)[idx].double().cpu().numpy(), 1e-300)
            G = np.maximum(ex.table(beliefs[fs, fp]), 1e-300)
            ck = {"exact table -> Bayes": float(np.abs(ex.predict(G) - b).max()),
                  "factored filter -> `factored`": float(np.abs(ex.predict(ex.table(fact[fs, fp])) - f).max())}
            check(ck)
            self.info["checks"].update({f"fits: {k}": v for k, v in ck.items()})
            gap = float((b * (np.log(b) - np.log(f))).sum(1).mean())
            self.info["gap"], self.info["fit_rows"] = gap, m
            if gap < 1e-12:
                for k in FITS:
                    if k in names:
                        self.info["skipped"][k] = "factored = Bayes here: nothing to split"
            else:
                self._setup_fits(ex, beliefs, inputs, fact, fs, fp, f, b, G, shortcut, dev)

    def _setup_fits(self, ex, beliefs, inputs, fact, fs, fp, f, b, G, shortcut, dev):
        by_pair = "fisher_pairs" in self.names
        P = parts(G, f, b, ex.shape, ex.hmm, ex.predict, pairs=by_pair)
        kinds = list(pair_types(ex.hmm))
        D = dict(P)
        if shortcut:
            sd = shortcut_directions(ex, beliefs[fs, fp - 2], beliefs[fs, fp - 1], inputs[fs, fp - 1],
                                     inputs[fs, fp], f)
            err = float(np.abs(sd["first order"] - P["first order"]).max())
            check({"shortcut: first order": err})
            self.info["eta2 of r"] = {}
            for name, d in sd["proxies"].items():
                D[f"{name}:proxy"], D[f"{name}:resid"] = d["proxy"], d["resid"]
                self.info["eta2 of r"][name] = d["eta2"]
        plain = len(D)  # the directions after these are only for the adjusted fits
        adjust = [k for k in ("fisher_split", "fisher_pairs") if k in self.names]
        if adjust:
            D[PAIRS] = P["bayes"] - P["first order"]
            D.update(signal_directions(ex, fact[fs, fp], f))
        self.dnames = list(D)
        U = np.stack([D[k] for k in self.dnames])  # (nd, m, V)
        FU = f[None] * U
        self.gram = gram_matrix(f, U)
        ix = {k: i for i, k in enumerate(self.dnames)}
        self.bayes = ix["bayes"]
        self.fits = {}
        if "fisher_split" in self.names:
            self.fits["fisher_split"] = ("fisher_split", "", ["first order"] + kinds)
        if by_pair:
            self.fits["fisher_pairs"] = ("fisher_pairs", "", pair_split(P, ex.hmm))
        if shortcut:
            for name in PROXIES:
                self.fits[f"g_shortcut:{name}"] = ("g_shortcut", f"{name}/", [f"{name}:proxy", f"{name}:resid"] + kinds)
        self.fit_idx = {k: [ix[p] for p in v[2]] for k, v in self.fits.items()}
        self.beta = {}
        sizes = {"bayes": 0.5 * self.gram[self.bayes, self.bayes]}  # the parts as Bayes takes them, per fit
        for k, idx in self.fit_idx.items():
            c, beta, resid = fit_from_sums(self.gram, self.gram[:, self.bayes], self.gram[self.bayes, self.bayes],
                                           idx, self.bayes)
            self.beta[k] = beta
            self.info[f"bayes fit: {k}"] = {"coefficients": dict(zip(self.fits[k][2], beta.tolist())), "resid": resid}
            sizes[k] = {p: 0.5 * bi ** 2 * self.gram[i, i] for p, bi, i in zip(self.fits[k][2], beta, idx)}
        self.info["half_sq_norm"] = sizes
        self.adjusted = {k: AdjustedFit(self.gram, self.dnames, self.fits[k][2]) for k in adjust}
        self.info["adjusted"] = {k: a.info() for k, a in self.adjusted.items()}
        if by_pair:  # per pair type: the pairs' sizes summed vs the size of their sum (as in pairs_by_type)
            names, beta = self.fits["fisher_pairs"][2], self.beta["fisher_pairs"]
            self.info["fisher_pairs: by type"] = {}
            for kind in kinds:
                sel = [(i, bi) for n, i, bi in zip(names, self.fit_idx["fisher_pairs"], beta) if n.split(":")[0] == kind]
                ii, bs = [i for i, _ in sel], np.array([bi for _, bi in sel])
                self.info["fisher_pairs: by type"][kind] = {
                    "pairs": len(sel),
                    "sum of the pairs' sizes": float(sum(0.5 * bi ** 2 * self.gram[i, i] for i, bi in sel)),
                    "size of the pairs' sum": float(0.5 * bs @ self.gram[np.ix_(ii, ii)] @ bs)}
        d = np.sqrt(np.diag(self.gram))[:plain]
        self.info["directions"] = self.dnames[:plain]
        self.info["correlations"] = (self.gram[:plain, :plain] / np.outer(d, d)).tolist()
        self.frows = torch.as_tensor(fs * self.L + fp, device=dev)
        self.f = torch.tensor(f, dtype=torch.float64, device=dev)
        self.lf = torch.log(self.f)
        self.W = torch.tensor(FU, dtype=torch.float64, device=dev)
        self.has_fits = True

    # ---------------------------------------------------------------- one evaluation
    def start(self, E: int) -> None:
        if self.has_fits:
            self.h = torch.zeros(E, len(self.dnames), dtype=torch.float64, device=self.f.device)
            self.dd = torch.zeros(E, dtype=torch.float64, device=self.f.device)

    def update(self, a: int, b: int, logp: torch.Tensor) -> None:
        """logp (E, b - a, L, V) of sequences a:b."""
        if not self.has_fits:
            return
        mask = (self.frows >= a * self.L) & (self.frows < b * self.L)
        if not mask.any():
            return
        pos = mask.nonzero().squeeze(1)
        local = self.frows[mask] - a * self.L
        E, V = logp.shape[0], logp.shape[-1]
        x = logp.reshape(E, -1, V)[:, local] - self.lf[pos]  # (E, r, V); <u_i, x> = <u_i, delta> as u_i is centred
        f = self.f[pos]
        self.h += torch.einsum("erv,drv->ed", x, self.W[:, pos])
        fx = (f * x).sum(-1)
        self.dd += ((f * x * x).sum(-1) - fx ** 2).sum(-1)

    def results(self, add, acts: list[torch.Tensor] | None = None, final_ln: torch.Tensor | None = None) -> None:
        """Write the rows of this evaluation through add(member, metric, layer, target, value).
        acts: the probe rows' residual stream per stage (E, R, D); final_ln: after the final norm."""
        if self.has_fits:
            m = len(self.frows)
            h, dd = (self.h / m).cpu().numpy(), (self.dd / m).cpu().numpy()
            for e in range(len(h)):
                for k, (metric, prefix, names) in self.fits.items():
                    c, _, resid = fit_from_sums(self.gram, h[e], dd[e], self.fit_idx[k], self.bayes)
                    for p, ci, bi in zip(names, c, self.beta[k]):
                        label = p.split(":")[-1] if metric == "g_shortcut" else p
                        add(e, metric, "", f"{prefix}frac:{label}", ci / bi)
                    add(e, metric, "", f"{prefix}resid", resid)
                    if metric == "fisher_split":
                        add(e, metric, "", "phi", h[e, self.bayes] / self.gram[self.bayes, self.bayes])
                        add(e, metric, "", "step", 0.5 * dd[e])
                    if k in self.adjusted:
                        for target, v in self.adjusted[k].values(h[e], float(dd[e])).items():
                            add(e, metric, "", target, v)
        if self.has_probes and acts is not None:
            from .analysis import _fit_affine, _r2
            stages = {str(i): a for i, a in enumerate(acts)}
            if final_ln is not None:
                stages["final_ln"] = final_ln
            stages["concat"] = None
            tr, te = slice(0, self.n_ok_tr), slice(self.n_ok_tr, None)
            Y = self.Y
            for layer, a in stages.items():
                for e in range(acts[0].shape[0]):
                    if layer == "concat":
                        X = torch.cat([s[e, self.ok] for s in acts], 1).double()
                    else:
                        X = a[e, self.ok].double()
                    W, b0 = _fit_affine(X[tr], Y[tr], self.ridge)
                    Yh = X[te] @ W + b0
                    for k in self.tnames:
                        sl = self.splits[k]
                        add(e, "r2", layer, k, _r2(Y[te, sl], Yh[:, sl]))
                    for g, (_, cols) in self.groups.items():
                        cl = torch.as_tensor(cols, device=Y.device)
                        add(e, "r2", layer, g, _r2(Y[te][:, cl], Yh[:, cl]))
