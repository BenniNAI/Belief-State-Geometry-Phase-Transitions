"""Is the model at the `unigram` level because it predicts token frequencies and nothing else?

A small KL(unigram || model) does not settle that: its minimum can also be the moment where a
falling error of the output distribution and a growing use of the context balance, and if all
tokens are equally frequent, "learned the frequencies" and "learned nothing" look the same. With
eval.unigram_stage: true, `bsg.analysis.evaluate` measures the parts separately.

Write l_t(x) for the model's log-probability of token x at position t averaged over contexts, and
g_t ∝ exp(l_t) for its best context-free summary. For the context-free unigram distribution u

    mean over contexts of KL(u || m)  =  KL(u || g_t)  +  mean over contexts of KL(g_t || m)

holds exactly. The metrics (metrics.csv; per position in per_position.npz):

  unigram_static      KL(u || g): the context-free part is not (yet) the token frequencies
  context_dependence  mean KL(g || m): the output depends on the context, usefully or not;
                      0 if and only if the model ignores its context
  context_signal      covariance, over contexts, of the model's log-probabilities with the Bayes
                      probabilities (summed over tokens), divided by its value for Bayes itself:
                      0 = no useful context dependence, 1 = all of it
  unigram_slope, unigram_r2
                      regression over tokens of l (averaged over positions) on log u:
                      0 = unrelated to the token frequencies (a uniform output has slope 0),
                      1 = log-probabilities follow them. Only if the frequencies are unequal.

A pure frequency-guessing stage has unigram_slope ≈ 1 with context_dependence and context_signal
≈ 0. `unigram_stage.npz` keeps l_t and the token counts seen in training at every checkpoint, so
the output can also be compared with the frequencies actually observed so far.
"""
from __future__ import annotations

import torch


class UnigramStage:
    """Accumulates the sums over contexts; `result()` returns the quantities above."""

    def __init__(self, unigram: torch.Tensor, E: int, L: int):
        self.log_u = unigram.double().log()  # (V,)
        V, dev = unigram.shape[0], unigram.device
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
        self.n = 0
        self.logp, self.p_logp = z(E, L, V), z(E, L)  # model: sum of log m, sum of Σ_x b log m
        self.b, self.logb, self.b_logb = z(L, V), z(L, V), z(L)  # Bayes: the same with m = b

    def update(self, logp: torch.Tensor, pb: torch.Tensor) -> None:
        """logp (E, n, L, V) model log-probabilities, pb (n, L, V) Bayes probabilities."""
        logb = pb.clamp_min(1e-300).log()
        self.n += pb.shape[0]
        self.logp += logp.sum(1)
        self.p_logp += (pb * logp).sum((1, 3))
        self.b += pb.sum(0)
        self.logb += logb.sum(0)
        self.b_logb += (pb * logb).sum((0, 2))

    def result(self) -> dict:
        n, u = self.n, self.log_u.exp()
        l, b = self.logp / n, self.b / n
        log_z = torch.logsumexp(l, -1)  # (E, L)
        cov_m = self.p_logp / n - (b * l).sum(-1)  # (E, L)
        cov_b = self.b_logb / n - (b * self.logb / n).sum(-1)  # (L,)
        out = {
            "mean_logp": l,  # (E, L, V)
            "static": (u * (self.log_u - l)).sum(-1) + log_z,  # (E, L)
            "context": -log_z,  # (E, L)
            "signal": cov_m.sum(-1) / cov_b.sum().clamp_min(1e-300),  # (E,)
        }
        x = self.log_u - self.log_u.mean()
        if x.abs().max() > 1e-9:  # unequal token frequencies
            y = l.mean(1)
            y = y - y.mean(-1, keepdim=True)
            slope = (y @ x) / (x @ x)
            res = (y - slope[:, None] * x).pow(2).sum(-1)
            out["slope"] = slope  # (E,)
            out["r2"] = 1.0 - res / y.pow(2).sum(-1).clamp_min(1e-300)
        return out
