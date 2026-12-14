#!/usr/bin/env python3
"""Task A / R1 Q10: runtime vs series length T, log-log, at a FIXED
(delta, ell/window) -- i.e. the cost of one complete detection on one series
as data volume grows, not the grid-search cost reported elsewhere in Task A
(see cpd/compare.py's hyperparameter policy note).

Every timed call starts from already-binned counts (binning is excluded for
all methods) and ends with a change-point estimate: the baselines receive the
per-bin counts of `bin_events`, as in the accuracy benchmarks, and ours the
cumulative counts of `binned_counts` followed by argmax |Delta|, as in
cpd/compare.py. l2 segmentation uses the O(n) cumulative-sum solver, which
returns Dynp's split exactly (tests/test_baselines.py); timing Dynp itself
would charge the method for ruptures' O(n^2) general-purpose solver.

Usage: python3 scripts/run_runtime_scaling.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.baselines import (  # noqa: E402
    bin_events,
    bocpd,
    cusum_practical,
    kernel_cpd,
    l2_segmentation,
    warm_up,
    windowed_glr,
)
from cpd.detect import binned_counts, discrete_derivative  # noqa: E402
from cpd.paths import new_root  # noqa: E402
from cpd.simulate import simulate_flat_jump  # noqa: E402

B, DELTA, ELL, WINDOW = 500.0, 0.1, 4, 20
T_VALUES = (5, 10, 20, 40, 80, 160, 320, 640, 1280)
N_REPEATS = 7  # median of >=5 repeats, per REVISION_PLAN.md's verification standard
# Fast calls repeat until MIN_TOTAL_S of timed work (at most MAX_REPEATS
# calls): seven back-to-back 0.05 ms calls span well under a millisecond, so
# one burst of background load could otherwise set the median (it did, in a
# first run of this version: derivative 0.42 ms at n=6400 vs 0.13 ms at 12800).
MIN_TOTAL_S, MAX_REPEATS = 0.5, 5000
# NOTE: the original range topped out at T=160 (n_bins=1601). Fitting the
# scaling exponent over that range alone gave bocpd p=1.08 -- but extending
# to T=1280 (n_bins~12800) shows it climbing (bocpd's runtime ratio per
# doubling of n rises from ~2.1x towards ~3.1x, i.e. p rising towards the
# O(n^2) its full run-length posterior is built on). At n_bins in the low
# thousands, fixed per-call dispatch/allocation overhead still dominates the
# true FLOP cost, so a fit over too narrow a range
# understates their asymptotic cost -- the same lesson as the ruptures
# import-cost artifact this script's warm_up() call exists to avoid, just
# showing up as an UNDER- rather than OVER-estimate. The wider range here
# exists specifically to not repeat that mistake in the reported exponent.


def derivative_t_hat(cumulative):
    """Our detector end to end from cumulative counts, as in cpd/compare.py."""
    vals, ts = discrete_derivative(cumulative, DELTA, ELL, align="center")
    return float(ts[int(np.argmax(np.abs(vals)))])


def median_time(fn, n=N_REPEATS):
    times = []
    while len(times) < n or (sum(times) < MIN_TOTAL_S and len(times) < MAX_REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main() -> int:
    warm_up()
    outdir = os.path.join(new_root(), "results", "baselines")
    os.makedirs(outdir, exist_ok=True)

    rows = {m: [] for m in ("derivative", "cusum_practical", "windowed_glr", "bocpd", "l2_segmentation", "kernel_cpd")}
    n_bins_list = []

    print(f"delta={DELTA}  ell={ELL}  window={WINDOW}  median of >={N_REPEATS} repeats "
          f"(3 for bocpd), repeating fast calls up to {MIN_TOTAL_S}s / {MAX_REPEATS} calls\n")
    for T in T_VALUES:
        rng = np.random.default_rng(0)
        times = simulate_flat_jump(B, 2000.0, T / 2, T, rng=rng)
        cumulative, _ = binned_counts(times, DELTA, t_max=T)  # ours
        counts, _ = bin_events(times, DELTA, t_max=T)  # baselines
        n_bins = len(counts)
        n_bins_list.append(n_bins)

        rows["derivative"].append(median_time(lambda: derivative_t_hat(cumulative)))
        rows["cusum_practical"].append(median_time(lambda: cusum_practical(counts, DELTA, window=WINDOW)))
        rows["windowed_glr"].append(median_time(lambda: windowed_glr(counts, DELTA, window=WINDOW)))
        rows["bocpd"].append(median_time(lambda: bocpd(counts, DELTA, hazard_mean_time=T), n=3))
        rows["l2_segmentation"].append(median_time(lambda: l2_segmentation(counts, DELTA, solver="cumsum")))
        rows["kernel_cpd"].append(median_time(lambda: kernel_cpd(counts, DELTA)))

        print(f"T={T:4d}  n_bins={n_bins:5d}  " +
              "  ".join(f"{m}={rows[m][-1]*1000:8.3f}ms" for m in rows))

    # fit log-log slopes (empirical scaling exponent)
    logn = np.log(n_bins_list)
    print("\nEmpirical scaling exponent (runtime ~ n_bins^p), fit over the full range:")
    slopes = {}
    for m, vals in rows.items():
        logt = np.log(np.maximum(vals, 1e-9))
        p = np.polyfit(logn, logt, 1)[0]
        slopes[m] = p
        print(f"  {m:16s} p={p:.2f}")

    path = os.path.join(outdir, "runtime_scaling.npz")
    np.savez_compressed(
        path,
        T_values=np.array(T_VALUES), n_bins=np.array(n_bins_list),
        **{f"{m}__runtime": np.array(v) for m, v in rows.items()},
        **{f"{m}__slope": np.array(p) for m, p in slopes.items()},
        delta=DELTA, ell=ELL, window=WINDOW,
    )
    print(f"\nSaved -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
