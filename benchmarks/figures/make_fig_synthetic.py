#!/usr/bin/env python3
"""Synthetic settings 1 & 2: mean detection error, method x signal strength.

This is a NULL result and is deliberately drawn as a coloured table rather
than a line plot. The message is a pattern -- "every method reaches exactly
zero once A/B >~ 0.4, and below that ours is mid-pack, not best" -- not a
trajectory. A line plot would also have to cope with exact zeros on a log
axis, and would spend four fifths of its width on a flat floor.

Including it matters: R1 Q5 asked why benchmarks were omitted, and showing
the regime where our method does NOT win is what makes the tree and COVID
comparisons credible. See TASK_A_FINDINGS.md section 3.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import set_style, figsize, savefig  # noqa: E402
from fig_style import METHOD_ORDER, label_of  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results", "baselines")

PANELS = [("flat", "(a) flat baseline"),
          ("trend", "(b) quadratic-trend baseline")]


def main():
    set_style(spines="box")
    z = np.load(os.path.join(RESULTS, "synthetic_production.npz"))
    ratios = z["flat__a_over_b"]
    methods = [m for m in METHOD_ORDER if f"flat__{m}__mean" in z]

    grids = {p: np.array([z[f"{p}__{m}__mean"] for m in methods])
             for p, _ in PANELS}
    vmax = max(g.max() for g in grids.values())

    fig, axes = plt.subplots(
        1, 2, figsize=figsize(width_fraction=1.0, aspect=0.42),
        sharey=True, gridspec_kw=dict(wspace=0.08),
    )

    for ax, (key, title) in zip(axes, PANELS):
        g = grids[key]
        # light-to-dark single hue: zero error should RECEDE (the point is
        # how much of the table is zero), which viridis would invert by
        # rendering zeros as its most saturated colour
        im = ax.imshow(g, cmap="Blues", vmin=0.0, vmax=vmax,
                       aspect="auto", origin="upper")

        for r in range(g.shape[0]):
            for c in range(g.shape[1]):
                v = g[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                        fontsize=6.4,
                        color="white" if v > 0.55 * vmax else "0.25")

        ax.set_xticks(range(len(ratios)))
        ax.set_xticklabels([f"{r:g}" for r in ratios], fontsize=7.6)
        ax.set_xlabel(r"$A/B$", fontsize=9)
        ax.set_title(title, fontsize=8.6, pad=5)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, len(ratios), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)

    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([label_of(m) for m in methods], fontsize=7.8)

    cbar = fig.colorbar(im, ax=axes, fraction=0.028, pad=0.015)
    cbar.set_label("mean error (time units)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5)

    savefig(fig, "taskA-synthetic-heatmap", outdir=HERE)
    print("wrote taskA-synthetic-heatmap.pdf/.png")


if __name__ == "__main__":
    main()
