#!/usr/bin/env python3
"""Task A setting 3: our detector vs baselines on the tree + high-degree
vertex model, D in {2000, 4000, 6000, 8000}.

Every trial uses a FRESH independent tree (cpd.simulate.simulate_tree), per
Task 0's finding (P2) that sharing one tree across trials understates error.

cusum_oracle's "true" rate isn't a single constant here -- lambda(t) is the
infection-front size, which itself evolves as the tree fills in (see
main.tex:540-546) -- so "oracle" is defined the same way as setting 2's
non-stationary case: the empirical LOCAL rate in a window immediately
before/after t*, i.e. the best constant summary an oracle could give CUSUM,
not genuine foreknowledge of the answer.

Usage:
    python3 scripts/run_baseline_comparison_tree.py --config pilot
    python3 scripts/run_baseline_comparison_tree.py --config production
    python3 scripts/run_baseline_comparison_tree.py --config lowD
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.baselines import warm_up  # noqa: E402
from cpd.compare import SECOND_PARAM, aggregate, run_one_trial  # noqa: E402
from cpd.paths import new_root  # noqa: E402
from cpd.simulate import simulate_tree  # noqa: E402

H = 18  # balanced binary tree, ~524k vertices -- matches heatmaps_si/ and the paper's D_4000 figure
D_VALUES_DEFAULT = (2000, 4000, 6000, 8000)
ORACLE_WINDOW = 1.0  # time units on each side of t* used to estimate local oracle rates


def local_oracle_rates(times: np.ndarray, t_star: float, window: float = ORACLE_WINDOW):
    """Empirical local rate just before/after t*: the best constant summary
    an oracle could hand to CUSUM for a genuinely time-varying lambda(t)."""
    pre = ((times >= t_star - window) & (times < t_star)).sum()
    post = ((times >= t_star) & (times < t_star + window)).sum()
    lambda0 = max(pre / window, 1e-6)
    lambda1 = max(post / window, 1e-6)
    return lambda0, lambda1


CONFIGS = {
    "pilot": dict(n_trials=8, d_values=(2000, 8000)),
    "production": dict(n_trials=40, d_values=D_VALUES_DEFAULT),
    # below the production range, where the 2nd derivative stops being enough
    "lowD": dict(n_trials=40, d_values=(800, 1000, 1500)),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(CONFIGS), default="pilot")
    ap.add_argument("--outdir", default=os.path.join(new_root(), "results", "baselines"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    os.makedirs(args.outdir, exist_ok=True)
    warm_up()  # pay ruptures' one-time import cost before any timed call

    print(f"config={args.config}  h={H}  d_values={cfg['d_values']}  "
          f"n_trials={cfg['n_trials']}\n")

    rows = []
    geom = {"t_star": [], "t_max": []}  # per-trial, for the random-guess reference
    for D in cfg["d_values"]:
        rng = np.random.default_rng(args.seed + D)
        t0 = time.perf_counter()
        trials = []
        t_stars, t_maxes = [], []
        for _ in range(cfg["n_trials"]):
            times, t_star = simulate_tree(H, D, d=2, rng=rng)
            t_max = float(times[-1])
            lambda0, lambda1 = local_oracle_rates(times, t_star)
            out = run_one_trial(times, t_star, t_max, lambda0=lambda0, lambda1=lambda1)
            trials.append(out)
            t_stars.append(t_star)
            t_maxes.append(t_max)
        elapsed = time.perf_counter() - t0
        stats = aggregate(trials)
        rows.append((D, stats))
        geom["t_star"].append(t_stars)
        geom["t_max"].append(t_maxes)

        print(f"  D={D:5d}  [{elapsed:5.1f}s, {cfg['n_trials']} trials]")
        for m, s in sorted(stats.items(), key=lambda kv: kv[1].mean):
            print(f"      {m:16s} mean={s.mean:7.3f}  median={s.median:7.3f}  "
                  f"iqr=({s.iqr[0]:.2f},{s.iqr[1]:.2f})  runtime={s.mean_runtime*1000:7.3f}ms")

    methods = sorted({m for _, stats in rows for m in stats})
    out = {"D": np.array([r[0] for r in rows])}
    for m in methods:
        out[f"{m}__mean"] = np.array([s[m].mean if m in s else np.nan for _, s in rows])
        out[f"{m}__median"] = np.array([s[m].median if m in s else np.nan for _, s in rows])
        out[f"{m}__iqr_lo"] = np.array([s[m].iqr[0] if m in s else np.nan for _, s in rows])
        out[f"{m}__iqr_hi"] = np.array([s[m].iqr[1] if m in s else np.nan for _, s in rows])
        out[f"{m}__runtime"] = np.array([s[m].mean_runtime if m in s else np.nan for _, s in rows])
        # per-trial errors, (n_D, n_trials) -- needed for distribution plots.
        # Aggregates alone hide that our method's mean is inflated by a few
        # failures (D=2000: mean 0.309 vs median 0.043), which understates it.
        out[f"{m}__errors"] = np.array(
            [s[m].errors if m in s else np.full(cfg["n_trials"], np.nan) for _, s in rows]
        )
        # per-trial winning hyperparameters, (n_D, n_trials): delta for every
        # method, plus ell (ours) or window in bins (cusum_practical,
        # windowed_glr). Each is the FIRST best setting the grid search met
        # (delta ascending, then ell/window ascending), and best settings tie
        # often: at D=4000, 26 of 40 trials have more than one optimal ell,
        # mostly among the even orders. Read a saved ell as an optimal choice,
        # not the only one.
        out[f"{m}__delta"] = np.array(
            [[p[0] for p in s[m].params] if m in s else np.full(cfg["n_trials"], np.nan)
             for _, s in rows]
        )
        if m in SECOND_PARAM:
            out[f"{m}__{SECOND_PARAM[m]}"] = np.array(
                [[p[1] for p in s[m].params] if m in s else np.full(cfg["n_trials"], np.nan)
                 for _, s in rows]
            )

    out["t_star"] = np.array(geom["t_star"])
    out["t_max"] = np.array(geom["t_max"])

    path = os.path.join(args.outdir, f"tree_{args.config}.npz")
    np.savez_compressed(path, **out, h=H, n_trials=cfg["n_trials"], seed=args.seed)
    print(f"\nSaved -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
