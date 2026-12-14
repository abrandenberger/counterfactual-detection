#!/usr/bin/env python3
"""Task B figure B3: SI vs SEIR on the SAME graph with the same hub (R1 Q7).

Corrected version. The first version compared SEIR on G(n, 3/n) with SI on the
paper's binary tree, which changed process and graph at once. Every panel here
compares SI and SEIR that share the graph, the hub, and the initial seeds
(paired per trial in scripts/run_seir_comparison.py), so differences are down
to the process alone. The tree is not drawn.

Top row    one paired realization (D = trace_D): N(t), Delta^2, Delta^5 for
           both processes on a common time axis, each derivative scaled by its
           own peak; dashed verticals mark each process's t*.
Bottom     c  detection rate P(error < 5 delta) vs hub degree, both processes.
              A RATE, not mean error, because the two epidemics run for very
              different durations (SI finishes in under half the time), which
              shrinks SI's absolute errors and chance level for reasons that
              have nothing to do with detection. D = 0 is each process's
              empirical null.
           d  SEIR observable (ell = 2): S->E, E->I, and S->E pushed through
              the reporting-delay operator with an Exp(sigma) kernel. Mean
              error is fine here: all three share one epidemic.
           e  realized hub event size / D: SI reaches exactly D, SEIR
              D * Beta(1, gamma/beta) (shaded: mean +- sd).

Also writes taskB-seir-traces-raw: panels a, b1, b2 alone, with the RAW
derivative values (counts per bin of width delta) rather than peak-scaled, for
sanity-checking the paired realization.

Usage: python3 new/figures/make_fig_seir.py [--config production]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from paper_style import COLORS, QUALITATIVE, figsize, savefig, set_style  # noqa: E402

PROC = {
    "si": dict(color=QUALITATIVE[0], label="SI"),
    "seir": dict(color=COLORS["red"], label="SEIR"),
}
ELL_COLOR = {2: COLORS["red"], 3: QUALITATIVE[0], 5: QUALITATIVE[2]}
ELL_MARKER = {2: "o", 3: "s", 5: "^"}


def log_x(ax, D):
    """Log axis with the D=0 null parked just left of 10^3."""
    x = np.where(D == 0, D[D > 0].min() / 2.2, D).astype(float)
    ax.set_xscale("log")
    ax.set_xticks([x[0], 1e3, 1e4])
    ax.set_xticklabels(["0", "$10^3$", "$10^4$"])
    ax.set_xlabel("hub degree $D$")
    return x


def fig_traces_raw(z, figdir):
    """Panels a, b1, b2 on their own, derivatives in RAW units.

    The main figure scales each derivative to its own peak, which makes the
    two processes' shapes comparable but hides their sizes -- including how
    much taller SI's own background curvature is than SEIR's. This version
    shows the actual values: the ell-th difference of the cumulative count on
    the delta grid, in counts, exactly as the detector sees it.
    """
    set_style()
    trace_D = int(z["trace_D"])
    delta = float(z["delta"])
    # Sized for inspection rather than the paper's text width (345 pt = 4.8 in),
    # with the fonts scaled up alongside so they stay readable.
    fig, axes = plt.subplots(1, 3, figsize=figsize(2.2, aspect=0.36))
    title_fs, label_fs, tick_fs = 13, 12, 10.5

    ax = axes[0]
    for p in ("si", "seir"):
        c = np.asarray(z[f"trace_{p}_counts"], dtype=float)
        ax.plot(z[f"trace_{p}_grid"], c / c.max(), lw=2.0, **PROC[p])
        ax.axvline(float(z[f"trace_{p}_tstar"]), color=PROC[p]["color"],
                   lw=1.1, ls="--")
    ax.set_ylabel(r"$N(t)\,/\,N_{\max}$", fontsize=label_fs)
    ax.set_title(rf"a  $N(t)$, $D={trace_D}$", fontsize=title_fs, loc="left")
    ax.legend(frameon=False, fontsize=label_fs, loc="center right")

    print(f"raw trace check (D={trace_D}, delta={delta:g}):")
    for col, order in enumerate((2, 5), start=1):
        ax = axes[col]
        for p in ("si", "seir"):
            v = np.asarray(z[f"trace_{p}_d{order}"], dtype=float)
            ts = np.asarray(z[f"trace_{p}_ts{order}"], dtype=float)
            tstar = float(z[f"trace_{p}_tstar"])
            ax.plot(ts, v, lw=1.0, alpha=0.85, color=PROC[p]["color"])
            ax.axvline(tstar, color=PROC[p]["color"], lw=1.1, ls="--")
            i = int(np.argmax(np.abs(v)))
            j = int(np.argmin(np.abs(ts - tstar)))
            print(f"  {p.upper():4s} Delta^{order}: peak |value| {abs(v[i]):8.0f} at t={ts[i]:6.2f};"
                  f"  t*={tstar:6.2f}, value at t* {v[j]:+8.0f}")
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        ax.set_title(rf"b{col}  $\Delta^{order} N$", fontsize=title_fs, loc="left")
        ax.set_ylabel(rf"counts ($\delta={delta:g}$)", fontsize=label_fs)

    for ax in axes:
        ax.set_xlabel("time", fontsize=label_fs)
        ax.tick_params(labelsize=tick_fs)
    fig.tight_layout()
    savefig(fig, "taskB-seir-traces-raw", outdir=figdir)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="production")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--results", default=os.path.join(root, "results", "seir"))
    ap.add_argument("--figdir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    z = np.load(os.path.join(args.results, f"seir_{args.config}.npz"),
                allow_pickle=False)
    set_style()
    fig, axes = plt.subplots(2, 3, figsize=figsize(1.0, aspect=0.70))
    trace_D = int(z["trace_D"])
    delta = float(z["delta"])

    # ---------- top: one paired realization ----------
    ax = axes[0, 0]
    for p in ("si", "seir"):
        c = np.asarray(z[f"trace_{p}_counts"], dtype=float)
        ax.plot(z[f"trace_{p}_grid"], c / c.max(), lw=1.6, **PROC[p])
        ax.axvline(float(z[f"trace_{p}_tstar"]), color=PROC[p]["color"],
                   lw=0.9, ls="--")
    ax.set_ylabel(r"$N(t)\,/\,N_{\max}$")
    ax.set_title(rf"a  $N(t)$, $D={trace_D}$", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center right")

    for col, (order, lab) in enumerate(((2, r"$\Delta^2$"), (5, r"$\Delta^5$")), start=1):
        ax = axes[0, col]
        for p in ("si", "seir"):
            v = np.asarray(z[f"trace_{p}_d{order}"], dtype=float)
            peak = np.abs(v).max() or 1.0
            ax.plot(z[f"trace_{p}_ts{order}"], v / peak, lw=0.9, alpha=0.8,
                    color=PROC[p]["color"])
            ax.axvline(float(z[f"trace_{p}_tstar"]), color=PROC[p]["color"],
                       lw=0.9, ls="--")
        ax.set_title(f"b{col}  {lab}", fontsize=9, loc="left")
        if col == 1:
            ax.set_ylabel("scaled to peak")

    for ax in axes[0]:
        ax.set_xlabel("time")

    # ---------- c: the controlled comparison, as a detection rate ----------
    D = np.asarray(z["D_values"])
    thr = 5.0 * delta
    ax = axes[1, 0]
    x = log_x(ax, D)
    for li, ell in enumerate(z["ell_values"]):
        e = int(ell)
        ax.plot(x, np.nanmean(z["err_seir_exposure"][li] < thr, axis=-1),
                color=ELL_COLOR[e], marker=ELL_MARKER[e], lw=1.6, ms=4.5)
        ax.plot(x, np.nanmean(z["err_si"][li] < thr, axis=-1),
                color=ELL_COLOR[e], marker=ELL_MARKER[e], lw=1.2, ms=4.5,
                ls="--", mfc="white")
    ax.set_ylabel(rf"P(error $<5\delta$)")
    ax.set_ylim(-0.04, 1.08)
    ax.set_title(r"c  Detection rate, S$\to$E", fontsize=9, loc="left")
    handles = [Line2D([], [], color=ELL_COLOR[int(l)], marker=ELL_MARKER[int(l)],
                      lw=1.4, ms=4, label=rf"$\ell={int(l)}$")
               for l in z["ell_values"]]
    handles += [Line2D([], [], color="0.3", lw=1.6, label="SEIR"),
                Line2D([], [], color="0.3", lw=1.2, ls="--", marker="o",
                       mfc="white", ms=4, label="SI")]
    # Drawn below the figure, not inside panel c: with production data no corner
    # of this axis is free (SI's ell=2 curve dips back to 0.53 at D=8000).
    panel_c_handles = handles

    # ---------- d: SEIR observable ----------
    ax = axes[1, 1]
    x = log_x(ax, D)
    li = int(np.where(z["ell_values"] == 2)[0][0])
    curves = [
        (z["err_seir_exposure"], dict(color=COLORS["red"], marker="o", lw=1.8,
                                      ms=4.5, label=r"S$\to$E")),
        (z["err_seir_onset"], dict(color=QUALITATIVE[2], marker="^", lw=1.5,
                                   ms=4.5, label=r"E$\to$I")),
        (z["err_seir_crosscheck"], dict(color="0.45", marker="x", lw=1.2, ms=5,
                                        ls="--", label=r"S$\to$E $+$ delay")),
    ]
    top = 0.0
    for arr, style in curves:
        m = np.nanmean(arr[li], axis=-1)
        top = max(top, float(np.nanmax(m)))
        ax.plot(x, m, **style)
    ax.set_ylabel("mean error")
    # Headroom so the three-row legend sits wholly above the tallest curve;
    # at 2.1x its last row still crossed the dashed cross-check line.
    ax.set_ylim(-0.2, top * 2.9)
    ax.set_title(r"d  SEIR observable, $\ell=2$", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.8,
              labelspacing=0.3)

    # ---------- e: realized event size ----------
    ax = axes[1, 2]
    keep = D > 0
    beta, gamma = float(z["beta"]), float(z["gamma"])
    b = gamma / beta
    mean_b, sd_b = 1.0 / (1.0 + b), np.sqrt(b / ((1 + b) ** 2 * (2 + b)))
    ax.axhspan(mean_b - sd_b, mean_b + sd_b, color=COLORS["red"], alpha=0.10, lw=0)
    ax.axhline(mean_b, color=COLORS["red"], lw=0.9, ls=":")
    for p, off in (("si", 0.94), ("seir", 1.06)):
        frac = z[f"secondary_{p}"][keep] / D[keep, None]
        ax.errorbar(D[keep] * off, np.nanmean(frac, axis=-1),
                    yerr=np.nanstd(frac, axis=-1), marker="o", ms=4, lw=1.4,
                    capsize=2.5, **PROC[p])
    ax.set_xscale("log")
    ax.set_xlabel("hub degree $D$")
    ax.set_ylabel(r"secondary $/\ D$")
    ax.set_ylim(0, 1.38)               # room above the SI line for the legend
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title("e  Realized event size", fontsize=9, loc="left")
    h, l = ax.get_legend_handles_labels()
    h.append(Patch(facecolor=COLORS["red"], alpha=0.18, lw=0))
    l.append(r"Beta$(1,\gamma/\beta)$")
    ax.legend(h, l, frameon=False, fontsize=6.5, loc="upper center", ncol=3,
              handlelength=1.4, columnspacing=0.7, borderaxespad=0.15)

    for ax in axes.ravel():
        ax.tick_params(labelsize=8)
    fig.legend(handles=panel_c_handles, frameon=False, fontsize=7.5, ncol=5,
               loc="lower left", bbox_to_anchor=(0.04, 0.0), handlelength=1.8,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    savefig(fig, "taskB-seir", outdir=args.figdir)
    plt.close(fig)
    fig_traces_raw(z, args.figdir)
    print("wrote taskB-seir, taskB-seir-traces-raw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
