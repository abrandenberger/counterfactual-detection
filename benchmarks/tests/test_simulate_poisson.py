"""Verification for the synthetic Poisson simulators (Task A settings 1, 2).

Run: python3 tests/test_simulate_poisson.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.simulate import (  # noqa: E402
    simulate_flat_jump,
    simulate_inhomogeneous_poisson,
    simulate_sine_jump,
)


def test_flat_jump_segment_counts_match_theory():
    """Each segment is homogeneous Poisson; count ~ Poisson(rate*duration)."""
    B, A, t_star, T = 1000.0, 500.0, 10.0, 20.0
    rng = np.random.default_rng(0)
    pre_counts, post_counts = [], []
    for _ in range(300):
        t = simulate_flat_jump(B, A, t_star, T, rng=rng)
        pre_counts.append(int((t < t_star).sum()))
        post_counts.append(int((t >= t_star).sum()))
    pre, post = np.array(pre_counts), np.array(post_counts)
    exp_pre, exp_post = B * t_star, (B + A) * (T - t_star)
    z_pre = (pre.mean() - exp_pre) / (pre.std() / np.sqrt(len(pre)))
    z_post = (post.mean() - exp_post) / (post.std() / np.sqrt(len(post)))
    assert abs(z_pre) < 4, f"pre-segment count biased: z={z_pre:.2f}"
    assert abs(z_post) < 4, f"post-segment count biased: z={z_post:.2f}"


def test_flat_jump_no_events_before_zero_or_after_T():
    rng = np.random.default_rng(1)
    t = simulate_flat_jump(500.0, 200.0, 5.0, 10.0, rng=rng)
    assert t.min() >= 0.0
    assert t.max() <= 10.0
    assert np.all(np.diff(t) >= 0), "must be sorted"


def test_flat_jump_zero_amplitude_is_homogeneous():
    """A=0 collapses to a single homogeneous-rate process."""
    rng = np.random.default_rng(2)
    t = simulate_flat_jump(800.0, 0.0, 10.0, 20.0, rng=rng)
    exp = 800.0 * 20.0
    assert abs(len(t) - exp) < 6 * np.sqrt(exp)


def test_sine_jump_matches_numerically_integrated_rate():
    """Thinning must reproduce the theoretical mean count in both segments."""
    B, A, t_star, T = 1000.0, 500.0, 10.0, 20.0
    exp_pre = quad(lambda s: B * (1 + np.sin(s)), 0, t_star)[0]
    exp_post = quad(lambda s: B * (1 + np.sin(s)) + A, t_star, T)[0]

    rng = np.random.default_rng(3)
    pre_counts, post_counts = [], []
    for _ in range(200):
        t = simulate_sine_jump(B, A, t_star, T, rng=rng)
        pre_counts.append(int((t < t_star).sum()))
        post_counts.append(int((t >= t_star).sum()))
    pre, post = np.array(pre_counts), np.array(post_counts)
    z_pre = (pre.mean() - exp_pre) / (pre.std() / np.sqrt(len(pre)))
    z_post = (post.mean() - exp_post) / (post.std() / np.sqrt(len(post)))
    assert abs(z_pre) < 4, f"pre-segment (sine) biased: z={z_pre:.2f}"
    assert abs(z_post) < 4, f"post-segment (sine) biased: z={z_post:.2f}"


def test_sine_jump_rate_envelope_not_exceeded_anywhere():
    """Sanity on the thinning envelope: binned empirical rate should never
    wildly exceed the true intensity's max (would indicate a broken accept
    probability, e.g. missing clip or wrong rate_max)."""
    B, A, t_star, T = 2000.0, 100.0, 5.0, 15.0
    rng = np.random.default_rng(4)
    t = simulate_sine_jump(B, A, t_star, T, rng=rng)
    counts, edges = np.histogram(t, bins=np.arange(0, T + 0.01, 0.05))
    empirical_rate = counts / 0.05
    true_max = B * 2 + A  # matches the envelope used internally
    # allow generous slack for a single bin's Poisson fluctuation
    assert empirical_rate.max() < true_max * 1.5, empirical_rate.max()


def test_generic_thinning_matches_convenience_functions():
    """simulate_inhomogeneous_poisson reproduces simulate_flat_jump's rate."""
    B, T = 500.0, 10.0
    rng1 = np.random.default_rng(5)
    rng2 = np.random.default_rng(5)
    a = simulate_inhomogeneous_poisson(lambda t: np.full_like(t, B), B, T, rng=rng1)
    # a flat rate needs no rejection, so this should match the exact
    # homogeneous count distribution (same seed stream consumption differs,
    # so compare distributions, not identical draws)
    exp = B * T
    assert abs(len(a) - exp) < 6 * np.sqrt(exp)


def test_reproducibility():
    a = simulate_flat_jump(500.0, 200.0, 5.0, 10.0, rng=np.random.default_rng(7))
    b = simulate_flat_jump(500.0, 200.0, 5.0, 10.0, rng=np.random.default_rng(7))
    c = simulate_flat_jump(500.0, 200.0, 5.0, 10.0, rng=np.random.default_rng(8))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)

    a2 = simulate_sine_jump(500.0, 200.0, 5.0, 10.0, rng=np.random.default_rng(7))
    b2 = simulate_sine_jump(500.0, 200.0, 5.0, 10.0, rng=np.random.default_rng(7))
    assert np.array_equal(a2, b2)


def test_jump_is_visible_in_binned_counts():
    """The abrupt change must actually show up -- a basic detectability check."""
    B, A, t_star, T = 200.0, 400.0, 10.0, 20.0
    rng = np.random.default_rng(9)
    t = simulate_flat_jump(B, A, t_star, T, rng=rng)
    bins = np.arange(0, T + 0.5, 0.5)
    counts, _ = np.histogram(t, bins=bins)
    pre_rate = counts[bins[:-1] < t_star].mean() / 0.5
    post_rate = counts[bins[:-1] >= t_star].mean() / 0.5
    assert post_rate > 2 * pre_rate, (pre_rate, post_rate)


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
