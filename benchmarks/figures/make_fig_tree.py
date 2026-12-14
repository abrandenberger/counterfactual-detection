#!/usr/bin/env python3
"""Detection error on the tree + high-degree-vertex model (R1 Q5).

Message: on the epidemic model the paper is actually about, our detector is
one to two orders of magnitude more accurate than every benchmark -- and
CUSUM given oracle rates is not merely worse, it is worse than guessing at
random, because it is a GLOBAL two-segment test applied to a rate that is
not globally two-piece constant.

Design notes.
* Log x-axis is not cosmetic: errors span 0.0005 to 31 time units (~5
  decades). On a linear axis our method is a sub-pixel sliver.
* Panel (a) shows all 40 per-trial errors, not just a summary. Our mean at
  D=2000 is 0.309 but the median is 0.043 -- a handful of failures carry
  the mean, so a mean-only plot would understate the method roughly 7x AND
  hide that the baselines are broadly spread too. The distribution is the
  honest object here.
* Neither panel draws the "random guess" reference any more. The number it
  marked (~11 time units) is still quoted in the caption, and is still
  computed -- not assumed -- by fig_style.random_guess_error, from each
  trial's OWN realised (t*, t_max) via E|U-t*| = (t*^2+(t_max-t*)^2)/(2 t_max).

--low-d writes taskA-tree-accuracy-lowD instead: panel (a) at D=1500, and
panel (b) over D = 800-8000, adding tree_lowD.npz (run_baseline_comparison_tree.py
--config lowD). Its D axis is logarithmic, since 800, 1000, 1500 and 2000
would overlap on a linear one.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import set_style, figsize, savefig  # noqa: E402
from fig_style import METHOD_ORDER, label_of, style_of  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results", "baselines")
D_STRIP = 4000  # the paper's headline D (main-text Figure 4 / D_4000_heatmap)
D_STRIP_LOW = 1500


def load(low_d):
    """D values and per-method error arrays (n_D, n_trials), sorted by D."""
    names = ["tree_lowD.npz", "tree_production.npz"] if low_d else ["tree_production.npz"]
    zs = [np.load(os.path.join(RESULTS, f)) for f in names]
    D = np.concatenate([z["D"] for z in zs])
    order = np.argsort(D)
    keys = [k for k in zs[-1].files if k.endswith("__errors")]
    z = {k: np.concatenate([zz[k] for zz in zs])[order] for k in keys}
    return D[order], z


def main(low_d=False):
    set_style(spines="box")
    d_strip = D_STRIP_LOW if low_d else D_STRIP
    D, z = load(low_d)
    i_strip = list(D).index(d_strip)
    rng = np.random.default_rng(0)

    methods = [m for m in METHOD_ORDER if f"{m}__errors" in z and m != "cusum_oracle"]
    # rank by median at the strip panel's D -- best at the top
    methods = sorted(methods, key=lambda m: np.median(z[f"{m}__errors"][i_strip]))

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=figsize(width_fraction=1.0, aspect=0.36, template=420),
        gridspec_kw=dict(width_ratios=[1.75, 1.0], wspace=0.40),
    )

    # ---- (a) per-trial distributions at one D ------------------------------
    ypos = {m: len(methods) - 1 - k for k, m in enumerate(methods)}
    for m in methods:
        e = z[f"{m}__errors"][i_strip]
        y = ypos[m]
        st = style_of(m)
        jitter = rng.uniform(-0.17, 0.17, size=e.size)
        ax.plot(e, y + jitter, linestyle="none", marker=st["marker"],
                markersize=2.9, color=st["color"], alpha=0.42,
                markeredgewidth=0, zorder=3)
        med = float(np.median(e))
        ax.plot([med, med], [y - 0.32, y + 0.32], color=st["color"],
                lw=2.0, solid_capstyle="butt", zorder=5)

    ax.set_xscale("log")
    # at D=1500 one of our trials scores 2.5e-5, off the left of the D=4000 range
    ax.set_xlim(1e-5 if low_d else 3e-4, 1.1e2)
    if low_d:
        # over 7 decades matplotlib would tick every other decade and drop the
        # minor ticks; keep both, as at D=4000, so the log scale reads at a glance
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=20))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.75, len(methods) - 0.25)
    ax.set_yticks([ypos[m] for m in methods])
    ax.set_yticklabels([label_of(m) for m in methods], fontsize=7.5)
    ax.tick_params(axis="y", which="both", length=0)  # categorical rows: no major or minor ticks
    ax.set_xlabel(r"detection error $|\hat{t}-t^{*}|$ ", fontsize=9)

    # NOTE: no extra "given true local rates" annotation -- the y-label
    # already says "oracle rates", and every placement for it collided with
    # the Kernel CPD row. The point it was making (a method handed
    # information ours never sees still finishes last) now rests entirely on
    # the caption: panel (a) no longer draws the random-guess reference.

    # Panel (a) is a SINGLE D, not a pool over the D of panel (b) -- say so
    # in-axes. The top row (ours) tops out at ~0.5, so the upper right is
    # empty at every D in the sweep.
    # at D=1500 our top row reaches ~4.6, right under the label: lift it clear of
    # that point without touching the inward top ticks
    ax.text(0.98, 0.96 if low_d else 0.94, rf"$D = {d_strip}$", transform=ax.transAxes,
            fontsize=8.5, color="0.25", va="top", ha="right")

    ax.text(0.0, 1.045, "(a)", transform=ax.transAxes, fontsize=9,
            va="bottom", ha="left")

    # ---- (b) median error vs D --------------------------------------------
    for m in methods:
        med = np.median(z[f"{m}__errors"], axis=1)
        ax2.plot(D, med, label=label_of(m), **style_of(m))
    ax2.set_yscale("log")
    ax2.set_xlabel(r"degree $D$", fontsize=9)
    ax2.set_ylabel("median error", fontsize=9)
    if low_d:
        ax2.set_xscale("log")
        ax2.set_xticks([1000, 2000, 4000, 8000])
        ax2.set_xticklabels(["1k", "2k", "4k", "8k"])
        ax2.xaxis.set_minor_formatter(NullFormatter())
        ax2.set_xlim(D[0] / 1.15, D[-1] * 1.15)
    else:
        ax2.set_xticks([2000, 4000, 6000, 8000])
        ax2.set_xticklabels(["2k", "4k", "6k", "8k"])
        ax2.set_xlim(D[0] - 400, D[-1] + 400)
    # must clear our own medians (0.015 at D=8000) -- an earlier, tighter
    # limit silently clipped the red curve off the bottom of the panel
    ax2.set_ylim(8e-3, 3e1)
    ax2.text(0.0, 1.06, "(b)", transform=ax2.transAxes, fontsize=9,
             va="bottom", ha="left")

    fig.subplots_adjust(left=0.215, right=0.985)
    name = "taskA-tree-accuracy-lowD" if low_d else "taskA-tree-accuracy"
    savefig(fig, name, outdir=HERE)
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main(low_d="--low-d" in sys.argv[1:])
