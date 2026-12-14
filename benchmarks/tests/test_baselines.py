"""Verification for cpd.baselines (Task A.2).

Standard set by REVISION_PLAN.md: "validate each benchmark on a case with a
known answer (CUSUM on a flat-baseline step should be near-optimal; if not,
the implementation is wrong, not the baseline)."

Run: python3 tests/test_baselines.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.baselines import (  # noqa: E402
    bin_events,
    bocpd,
    cusum_oracle,
    cusum_practical,
    kernel_cpd,
    l2_segmentation,
    run_all_baselines,
    warm_up,
    windowed_glr,
)
from cpd.simulate import simulate_flat_jump, simulate_sine_jump, simulate_trend_jump  # noqa: E402


def test_warm_up_absorbs_the_cold_start_cost():
    """l2_segmentation/kernel_cpd import ruptures lazily; the first call in a fresh
    process pays that import cost (observed: ~0.7s vs ~0.002s on repeat
    calls), which would misreport whichever method a script happens to call
    first as dramatically slower in an unaveraged (single-run) comparison
    like the COVID setting. warm_up() must absorb this before any timing.

    Uses a subprocess so THIS process's own prior imports (baselines.py may
    already be warm from earlier tests in the same run) can't mask the
    effect being tested.
    """
    import subprocess

    script = (
        "import sys, time; sys.path.insert(0, '.'); "
        "from cpd.baselines import l2_segmentation, warm_up; "
        "import numpy as np; "
        "warm_up(); "
        "t0 = time.perf_counter(); l2_segmentation(np.ones(10), 1.0); "
        "print(time.perf_counter() - t0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    post_warmup_call_time = float(proc.stdout.strip())
    assert post_warmup_call_time < 0.1, (
        f"l2_segmentation still slow ({post_warmup_call_time:.3f}s) after warm_up() -- "
        f"the import cost was not absorbed"
    )


# --- bin_events --------------------------------------------------------------

def test_bin_events_exact_assignment():
    times = np.array([0.05, 0.15, 0.25, 0.95, 1.05])
    counts, edges = bin_events(times, delta=0.1, t_max=1.1)
    assert edges[0] == 0.0 and np.isclose(edges[1], 0.1)
    assert counts[0] == 1   # [0,0.1): 0.05
    assert counts[1] == 1   # [0.1,0.2): 0.15
    assert counts[2] == 1   # [0.2,0.3): 0.25
    assert counts[9] == 1   # [0.9,1.0): 0.95
    assert counts[10] == 1  # [1.0,1.1): 1.05
    assert counts.sum() == 5


def test_bin_events_matches_manual_histogram():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0, 20, size=2000))
    counts, edges = bin_events(times, delta=0.5, t_max=20.0)
    expected, expected_edges = np.histogram(times, bins=np.arange(0, 20.01, 0.5))
    assert np.array_equal(counts, expected.astype(float))
    assert np.allclose(edges, expected_edges[:-1])


# --- cusum_oracle: formula correctness + localization -----------------------

def _brute_force_two_segment_ll(counts, delta, lambda0, lambda1, t):
    """Independent re-derivation via scipy.stats.poisson, for cross-checking
    cusum_oracle's closed-form ll(t)."""
    pre = poisson.logpmf(counts[:t], mu=lambda0 * delta).sum()
    post = poisson.logpmf(counts[t:], mu=lambda1 * delta).sum()
    return pre + post


def test_cusum_oracle_formula_matches_brute_force():
    rng = np.random.default_rng(1)
    counts = rng.poisson(5.0, size=40).astype(float)
    delta, lambda0, lambda1 = 1.0, 4.0, 9.0
    r = cusum_oracle(counts, delta, lambda0, lambda1)
    # ll in the result excludes the counts-independent log(N_i!) terms, which
    # are constant across t, so it should differ from the brute force by a
    # single t-independent offset
    n = len(counts)
    idx = np.arange(1, n)
    brute = np.array([_brute_force_two_segment_ll(counts, delta, lambda0, lambda1, t) for t in idx])
    offset = brute - r.score
    assert np.allclose(offset, offset[0], atol=1e-8), "should differ by a constant only"
    # and the argmax must agree exactly
    assert idx[np.argmax(brute)] * delta == r.t_hat


def test_cusum_oracle_localizes_clean_step_almost_exactly():
    """The known-answer case: oracle CUSUM on a flat baseline should be
    near-optimal. If this fails, the implementation is wrong."""
    B, A, t_star, T, delta = 500.0, 2000.0, 10.0, 20.0, 0.1
    errs = []
    rng = np.random.default_rng(2)
    for _ in range(30):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = cusum_oracle(counts, delta, B, A + B)
        errs.append(abs(r.t_hat - t_star))
    errs = np.array(errs)
    assert errs.mean() < 3 * delta, f"oracle CUSUM mean error {errs.mean():.3f}, expected < {3*delta}"


def test_cusum_oracle_degrades_when_baseline_is_nonstationary():
    """The plan's central claim: even ORACLE cusum (best-constant time-averaged
    rates) should do noticeably worse on a non-stationary baseline than on a
    flat one, at matched signal strength. If oracle CUSUM does just as well on
    both, the sine_jump simulator or the oracle formula has a bug."""
    from scipy.integrate import quad

    B, A, t_star, T, delta = 500.0, 800.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(3)

    flat_errs = []
    for _ in range(20):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = cusum_oracle(counts, delta, B, A + B)
        flat_errs.append(abs(r.t_hat - t_star))

    lambda0_avg = quad(lambda s: B * (1 + np.sin(s)), 0, t_star)[0] / t_star
    lambda1_avg = quad(lambda s: B * (1 + np.sin(s)) + A, t_star, T)[0] / (T - t_star)
    sine_errs = []
    for _ in range(20):
        times = simulate_sine_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = cusum_oracle(counts, delta, lambda0_avg, lambda1_avg)
        sine_errs.append(abs(r.t_hat - t_star))

    assert np.mean(sine_errs) > np.mean(flat_errs), (
        f"expected degradation on non-stationary baseline: "
        f"flat={np.mean(flat_errs):.3f} sine={np.mean(sine_errs):.3f}"
    )


# --- windowed_glr: formula correctness + localization ------------------------

def test_glr_formula_matches_brute_force():
    rng = np.random.default_rng(4)
    counts = rng.poisson(6.0, size=60).astype(float)
    delta, W = 1.0, 10
    r = windowed_glr(counts, delta, window=W)

    def brute(t):
        a, b = counts[t - W:t], counts[t:t + W]
        la = a.sum() / (W * delta)
        lb = b.sum() / (W * delta)
        lt = (a.sum() + b.sum()) / (2 * W * delta)
        ll_two = poisson.logpmf(a, mu=la * delta).sum() + poisson.logpmf(b, mu=lb * delta).sum()
        ll_one = poisson.logpmf(np.concatenate([a, b]), mu=lt * delta).sum()
        return 2 * (ll_two - ll_one)  # classical GLR statistic scale

    idx = np.arange(W, len(counts) - W)
    brute_vals = np.array([brute(t) for t in idx])
    # our G(t) should be proportional (factor 2) and rank-identical
    assert np.allclose(2 * r.score, brute_vals, atol=1e-6)
    assert idx[np.argmax(brute_vals)] * delta == r.t_hat


def test_glr_localizes_clean_step():
    B, A, t_star, T, delta = 500.0, 2000.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(5)
    errs = []
    for _ in range(30):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = windowed_glr(counts, delta, window=20)
        errs.append(abs(r.t_hat - t_star))
    assert np.mean(errs) < 5 * delta, np.mean(errs)


# --- cusum_practical ----------------------------------------------------------

def test_cusum_practical_localizes_clean_step_reasonably():
    B, A, t_star, T, delta = 500.0, 2000.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(6)
    errs = []
    for _ in range(30):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = cusum_practical(counts, delta, window=20)
        assert r.t_hat is not None
        errs.append(abs(r.t_hat - t_star))
    assert np.mean(errs) < 8 * delta, np.mean(errs)


def test_cusum_practical_worse_than_oracle_on_clean_step():
    """Sanity ordering: not having the true rates should not help."""
    B, A, t_star, T, delta = 500.0, 800.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(7)
    oracle_errs, practical_errs = [], []
    for _ in range(30):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        oracle_errs.append(abs(cusum_oracle(counts, delta, B, A + B).t_hat - t_star))
        r = cusum_practical(counts, delta, window=20)
        practical_errs.append(abs((r.t_hat if r.t_hat is not None else T) - t_star))
    assert np.mean(practical_errs) >= np.mean(oracle_errs) - 1e-9


# --- BOCPD ---------------------------------------------------------------------

def test_bocpd_localizes_clean_step():
    B, A, t_star, T, delta = 500.0, 2000.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(8)
    errs = []
    for _ in range(20):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = bocpd(counts, delta, hazard_mean_time=T)
        errs.append(abs(r.t_hat - t_star))
    assert np.mean(errs) < 10 * delta, np.mean(errs)


def test_bocpd_cp_prob_is_a_valid_probability_curve():
    rng = np.random.default_rng(9)
    times = simulate_flat_jump(500.0, 1000.0, 10.0, 20.0, rng=rng)
    counts, _ = bin_events(times, 0.2, t_max=20.0)
    r = bocpd(counts, 0.2, hazard_mean_time=20.0)
    assert np.all(r.score >= -1e-9) and np.all(r.score <= 1 + 1e-9)


# --- ruptures ------------------------------------------------------------------

def test_l2_segmentation_localizes_clean_step():
    B, A, t_star, T, delta = 500.0, 2000.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(10)
    errs = []
    for _ in range(30):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = l2_segmentation(counts, delta)
        assert r.t_hat is not None
        errs.append(abs(r.t_hat - t_star))
    assert np.mean(errs) < 5 * delta, np.mean(errs)


def test_l2_cumsum_solver_matches_dynp():
    """The O(n) solver must return Dynp's split exactly, on flat and curved
    baselines, at bin widths from sparse to dense counts."""
    rng = np.random.default_rng(15)
    n_compared = 0
    for baseline in ("flat", "quadratic"):
        for delta in (0.05, 0.2, 0.8):
            for A in (50.0, 200.0, 1000.0):
                for _ in range(10):
                    if baseline == "flat":
                        times = simulate_flat_jump(500.0, A, 10.0, 20.0, rng=rng)
                    else:
                        times = simulate_trend_jump(500.0, A, 1.0, 10.0, 20.0, rng=rng)
                    counts, _ = bin_events(times, delta, t_max=20.0)
                    fast = l2_segmentation(counts, delta, solver="cumsum")
                    exact = l2_segmentation(counts, delta)
                    assert fast.t_hat == exact.t_hat, (baseline, delta, A, fast.t_hat, exact.t_hat)
                    n_compared += 1
    # integer ties: a sparse series where many splits share the same cost
    for _ in range(50):
        counts = rng.poisson(0.5, size=rng.integers(5, 40)).astype(float)
        assert (l2_segmentation(counts, 1.0, solver="cumsum").t_hat
                == l2_segmentation(counts, 1.0).t_hat), counts
    assert n_compared == 180


def test_kernel_cpd_localizes_clean_step():
    B, A, t_star, T, delta = 500.0, 2000.0, 10.0, 20.0, 0.1
    rng = np.random.default_rng(11)
    errs = []
    for _ in range(30):
        times = simulate_flat_jump(B, A, t_star, T, rng=rng)
        counts, _ = bin_events(times, delta, t_max=T)
        r = kernel_cpd(counts, delta)
        assert r.t_hat is not None
        errs.append(abs(r.t_hat - t_star))
    assert np.mean(errs) < 5 * delta, np.mean(errs)


# --- run_all_baselines ----------------------------------------------------------

def test_run_all_skips_oracle_without_rates():
    counts, _ = bin_events(simulate_flat_jump(500, 1000, 10, 20, rng=np.random.default_rng(12)), 0.2, t_max=20)
    out = run_all_baselines(counts, 0.2)
    assert "cusum_oracle" not in out
    assert set(out) == {"cusum_practical", "windowed_glr", "bocpd", "l2_segmentation", "kernel_cpd"}


def test_run_all_includes_oracle_with_rates():
    counts, _ = bin_events(simulate_flat_jump(500, 1000, 10, 20, rng=np.random.default_rng(13)), 0.2, t_max=20)
    out = run_all_baselines(counts, 0.2, lambda0=500, lambda1=1500)
    assert "cusum_oracle" in out
    assert all(isinstance(v.runtime, float) and v.runtime >= 0 for v in out.values())


def test_run_all_can_select_subset():
    counts, _ = bin_events(simulate_flat_jump(500, 1000, 10, 20, rng=np.random.default_rng(14)), 0.2, t_max=20)
    out = run_all_baselines(counts, 0.2, methods=("l2_segmentation", "bocpd"))
    assert set(out) == {"l2_segmentation", "bocpd"}


# --- edge cases -----------------------------------------------------------------

def test_short_series_returns_none_not_crash():
    tiny = np.array([1.0, 2.0, 0.0])
    for fn, kw in [
        (cusum_oracle, dict(lambda0=1.0, lambda1=2.0)),
        (cusum_practical, dict(window=20)),
        (windowed_glr, dict(window=20)),
        (bocpd, dict()),
        (l2_segmentation, dict()),
        (kernel_cpd, dict()),
    ]:
        r = fn(tiny, 1.0, **kw)
        assert r.t_hat is None or isinstance(r.t_hat, float)


if __name__ == "__main__":
    import traceback

    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    width = max(len(k) for k, _ in tests)
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name:<{width}}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name:<{width}}  {exc}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
