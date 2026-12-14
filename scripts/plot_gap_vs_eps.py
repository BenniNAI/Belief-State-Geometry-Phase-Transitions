"""Plot the factored gap KL(Bayes || factored) per token against the noise level eps
(3 Mess3 settings, plus the paper's 3 Mess3 + 2 Bloch process if theory_paper5.csv exists).

Reads docs/noise_scaling/theory/theory_<setting>.csv (column dL_tok) for each factor setting and writes
docs/noise_scaling/theory/gap_vs_eps.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "docs" / "noise_scaling" / "theory"
SETTINGS = [  # fixed categorical order: (csv suffix, short label, legend label, color)
    ("sharp", "sharp", "3 Mess3 (x 0.05, α 0.85)", "#257de0"),
    ("intermediate", "intermediate", "3 Mess3 (x 0.1, α 0.8)", "#f47230"),
    ("paper", "paper Mess3", "3 Mess3 (x 0.15, α 0.6)", "#00b894"),
    ("paper5", "paper 5-factor", "3 Mess3 (x 0.15, α 0.6) + 2 Bloch (α 1, β 3)", "#f2a600"),
]
SWEEP_GRID = (0.002, 0.02)  # eps window of the sharp-setting sweep


def main():
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for name, short, label, color in SETTINGS:
        path = ROOT / f"theory_{name}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path).sort_values("eps")
        ax.fill_between(df.eps, df.dL_tok - 2 * df.dL_tok_se, df.dL_tok + 2 * df.dL_tok_se,
                        color=color, alpha=0.2, lw=0)
        ax.plot(df.eps, df.dL_tok, "-o", color=color, lw=2, ms=4, label=label)
        last = df.iloc[-1]
        ax.annotate(short, (last.eps, last.dL_tok), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color="0.25")

    # eps^2 guide, anchored at the sharp setting's smallest eps
    sharp = pd.read_csv(ROOT / "theory_sharp.csv").sort_values("eps")
    e = np.array([1e-3, 0.1])
    ax.plot(e, sharp.dL_tok.iloc[0] * 3 * (e / e[0]) ** 2, "--", color="0.55", lw=1)
    ax.text(0.03, sharp.dL_tok.iloc[0] * 3 * 30**2 * 1.6, "∝ ε²", color="0.4", fontsize=9)

    ax.axvspan(*SWEEP_GRID, color="0.5", alpha=0.08, lw=0)
    ax.text(np.sqrt(SWEEP_GRID[0] * SWEEP_GRID[1]), 0.97, "sweep grid", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color="0.4")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(right=1.6)
    ax.set_xlabel("noise ε")
    ax.set_ylabel("gap ΔL = KL(Bayes ‖ factored)  [nats / token]")
    ax.set_title("Factored gap vs noise level", loc="left")
    ax.grid(True, which="major", color="0.9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    out = ROOT / "gap_vs_eps.png"
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
