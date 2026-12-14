#!/usr/bin/env python3
"""Runtime vs series length (R1 Q10).

Message: our detector stays sub-millisecond across more than two decades of
series length, as do the other O(n) methods with vectorised implementations
(windowed GLR, exact l2 segmentation via cumulative sums), while BOCPD and
kernel CPD cross one second -- and the gap widens, because those two carry an
O(n^2) cost. Each point is one complete detection on one series, from binned
counts to a change-point estimate (see scripts/run_runtime_scaling.py).

Deliberate choice: slope GUIDES (dashed, in a corner key) rather than
annotated fitted exponents. Fitting over the full range gives bocpd 1.20,
but over the large-n half alone it is ~1.5 and still climbing -- at these n,
fixed per-call overhead still masks the asymptotic cost. Quoting either
number would claim a precision the data does not support; a reader can
instead see which guide each curve parallels.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import set_style, figsize, savefig  # noqa: E402
from fig_style import METHOD_ORDER, label_of, style_of  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results", "baselines")


def main():
    set_style(spines="box")
    z = np.load(os.path.join(RESULTS, "runtime_scaling.npz"))
    n = z["n_bins"].astype(float)

    fig, ax = plt.subplots(figsize=figsize(width_fraction=1.0, aspect=0.86))

    methods = [m for m in METHOD_ORDER if f"{m}__runtime" in z]
    # legend order = visual top-to-bottom at the right edge (slowest first)
    methods = sorted(methods, key=lambda m: -z[f"{m}__runtime"][-1])

    for m in methods:
        rt_ms = z[f"{m}__runtime"] * 1e3
        ax.plot(n, rt_ms, label=label_of(m), **style_of(m))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"series length $n$ (bins)")
    ax.set_ylabel(r"time per series (ms)")

    ax.set_xlim(38, 2.4e4)
    ax.set_ylim(8e-3, 3e4)

    # --- 1 second reference -------------------------------------------------
    # label at the right edge, below BOCPD and kernel CPD (both > 5 s at the
    # largest n) and far above the next curve, CUSUM (~17 ms)
    ax.axhline(1e3, color="0.45", lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(2.15e4, 1.18e3, r"1 s", fontsize=8, color="0.35",
            va="bottom", ha="right")

    # --- slope key ----------------------------------------------------------
    # Upper-left is empty below n~300 (the slowest method there, BOCPD, is
    # only ~29 ms), so both guides sit clear of the data.
    x0, x1 = 62.0, 300.0
    for exponent, y0, lab in ((1.0, 1.0e2, r"$\propto n$"),
                              (2.0, 6.0e2, r"$\propto n^{2}$")):
        y1 = y0 * (x1 / x0) ** exponent
        ax.plot([x0, x1], [y0, y1], color="0.45", lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.text(x1 * 1.12, y1, lab, fontsize=8.5, color="0.35", va="center")

    # legend right of the axes: with 6 series and a curve sweeping the full
    # diagonal, every in-axes position collides with data; one column in the
    # curves' top-to-bottom order at the right edge
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), ncol=1,
              fontsize=7.8, handlelength=1.8, borderpad=0.4,
              labelspacing=0.6)

    savefig(fig, "taskA-runtime-scaling", outdir=HERE)
    print("wrote taskA-runtime-scaling.pdf/.png")


if __name__ == "__main__":
    main()
