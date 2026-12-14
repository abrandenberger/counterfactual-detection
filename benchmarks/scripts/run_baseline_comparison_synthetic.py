#!/usr/bin/env python3
"""Task A settings 1 (flat baseline) and 2 (quadratic-trend baseline):
our detector vs CUSUM/GLR/BOCPD/l2-segmentation/kernel, across A/B.

Answers R1 Q5, R1 Q10, R2 Q5. See cpd/compare.py's module docstring for the
hyperparameter-fairness dead ends this design resolves, and TASK_A_FINDINGS.md
for the accuracy-comparison conclusion this run supports.

Usage:
    python3 scripts/run_baseline_comparison_synthetic.py --config pilot
    python3 scripts/run_baseline_comparison_synthetic.py --config production
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.baselines import warm_up  # noqa: E402
from cpd.compare import SECOND_PARAM, aggregate, run_one_trial  # noqa: E402
from cpd.paths import new_root  # noqa: E402
from cpd.simulate import simulate_flat_jump, simulate_trend_jump  # noqa: E402

B_DEFAULT = 500.0
T_DEFAULT = 20.0
T_STAR = 10.0
C_TREND = 1.0  # baseline grows to B*(1+C_TREND) over [0,T] -- see simulate_trend_jump

CONFIGS = {
    "pilot": dict(n_trials=10, a_over_b=(0.1, 0.3, 1.0)),
    "production": dict(n_trials=50, a_over_b=(0.05, 0.1, 0.2, 0.4, 0.6, 1.0, 2.0, 4.0)),
}


def _oracle_rates_flat(B, A, t_star, T):
    return B, B + A


def _oracle_rates_trend(B, A, c, t_star, T):
    x = lambda t: 1.0 + c * (t / T) ** 2
    lam0 = quad(lambda s: B * x(s), 0, t_star)[0] / t_star
    lam1 = quad(lambda s: B * x(s) + A, t_star, T)[0] / (T - t_star)
    return lam0, lam1


def run_setting(name, sim_fn, oracle_fn, a_over_b, n_trials, B, T, t_star, seed):
    rows = []
    for ratio in a_over_b:
        A = B * ratio
        lambda0, lambda1 = oracle_fn(B, A)
        rng = np.random.default_rng(seed + int(ratio * 1000))
        t0 = time.perf_counter()
        trials = []
        for _ in range(n_trials):
            times = sim_fn(A, rng)
            trials.append(
                run_one_trial(times, t_star, T, lambda0=lambda0, lambda1=lambda1)
            )
        elapsed = time.perf_counter() - t0
        stats = aggregate(trials)
        rows.append((ratio, A, stats))
        print(f"  {name} A/B={ratio:5.2f} (A={A:7.1f})  [{elapsed:5.1f}s, "
              f"{n_trials} trials]")
        for m, s in sorted(stats.items(), key=lambda kv: kv[1].mean):
            print(f"      {m:16s} mean={s.mean:7.3f}  median={s.median:7.3f}  "
                  f"iqr=({s.iqr[0]:.2f},{s.iqr[1]:.2f})  runtime={s.mean_runtime*1000:7.3f}ms")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(CONFIGS), default="pilot")
    ap.add_argument("--outdir", default=os.path.join(new_root(), "results", "baselines"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    os.makedirs(args.outdir, exist_ok=True)
    warm_up()  # pay ruptures' one-time import cost before any timed call

    B, T, t_star = B_DEFAULT, T_DEFAULT, T_STAR
    print(f"config={args.config}  B={B}  T={T}  t*={t_star}  "
          f"n_trials={cfg['n_trials']}  A/B={cfg['a_over_b']}\n")

    print("=== Setting 1: flat baseline ===")
    flat_rows = run_setting(
        "flat",
        lambda A, rng: simulate_flat_jump(B, A, t_star, T, rng=rng),
        lambda B_, A: _oracle_rates_flat(B_, A, t_star, T),
        cfg["a_over_b"], cfg["n_trials"], B, T, t_star, args.seed,
    )

    print("\n=== Setting 2: quadratic trend (main.tex sec 2.2 style) ===")
    trend_rows = run_setting(
        "trend",
        lambda A, rng: simulate_trend_jump(B, A, C_TREND, t_star, T, rng=rng),
        lambda B_, A: _oracle_rates_trend(B_, A, C_TREND, t_star, T),
        cfg["a_over_b"], cfg["n_trials"], B, T, t_star, args.seed,
    )

    # ---- save --------------------------------------------------------------
    def pack(rows):
        methods = sorted({m for _, _, stats in rows for m in stats})
        out = {"a_over_b": np.array([r[0] for r in rows]), "A": np.array([r[1] for r in rows])}
        for m in methods:
            out[f"{m}__mean"] = np.array([s[m].mean if m in s else np.nan for _, _, s in rows])
            out[f"{m}__median"] = np.array([s[m].median if m in s else np.nan for _, _, s in rows])
            out[f"{m}__iqr_lo"] = np.array([s[m].iqr[0] if m in s else np.nan for _, _, s in rows])
            out[f"{m}__iqr_hi"] = np.array([s[m].iqr[1] if m in s else np.nan for _, _, s in rows])
            out[f"{m}__runtime"] = np.array([s[m].mean_runtime if m in s else np.nan for _, _, s in rows])
            # per-trial errors and winning hyperparameters, (n_ratio, n_trials),
            # saved as in run_baseline_comparison_tree.py -- see its comment on
            # ties: a saved ell is AN optimal choice, not the only one
            nan_row = np.full(cfg["n_trials"], np.nan)
            out[f"{m}__errors"] = np.array([s[m].errors if m in s else nan_row for _, _, s in rows])
            out[f"{m}__delta"] = np.array(
                [[p[0] for p in s[m].params] if m in s else nan_row for _, _, s in rows]
            )
            if m in SECOND_PARAM:
                out[f"{m}__{SECOND_PARAM[m]}"] = np.array(
                    [[p[1] for p in s[m].params] if m in s else nan_row for _, _, s in rows]
                )
        return out

    path = os.path.join(args.outdir, f"synthetic_{args.config}.npz")
    np.savez_compressed(
        path,
        **{f"flat__{k}": v for k, v in pack(flat_rows).items()},
        **{f"trend__{k}": v for k, v in pack(trend_rows).items()},
        B=B, T=T, t_star=t_star, c_trend=C_TREND, n_trials=cfg["n_trials"], seed=args.seed,
    )
    print(f"\nSaved -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
