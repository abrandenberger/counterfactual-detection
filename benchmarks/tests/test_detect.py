"""Verification for cpd.detect -- the checks named in REVISION_PLAN.md Task 0.

Run: python3 -m pytest tests/test_detect.py -v
 or: python3 tests/test_detect.py   (prints a summary table)
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.special import comb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.detect import (  # noqa: E402
    binned_counts,
    derivative_legacy_loop,
    discrete_derivative,
    stencil_kernel,
)


# --- Check 1: annihilates polynomials of degree <= ell-1 --------------------
# The plan says "degree-(ell-2) polynomial -> ~0". That is the *sufficient*
# case the paper relies on (main.tex:237: an ell-order derivative subtracts a
# baseline behaving like a degree ell-2 polynomial). The true algebraic
# property is stronger -- the ell-th difference annihilates degree <= ell-1 --
# so we assert the stronger one, which implies the plan's requirement.

def test_annihilates_polynomials():
    rng = np.random.default_rng(0)
    grid = np.arange(200, dtype=float)
    for ell in range(1, 9):
        for deg in range(ell):  # degrees 0 .. ell-1
            coeffs = rng.normal(size=deg + 1)
            a = np.polyval(coeffs, grid / 200.0)
            vals, _ = discrete_derivative(a, delta=1.0, ell=ell)
            scale = max(np.abs(a).max(), 1.0) * 2.0**ell
            assert np.abs(vals).max() < 1e-9 * scale, (
                f"ell={ell} deg={deg}: max|D|={np.abs(vals).max():.3e}"
            )


def test_does_not_annihilate_degree_ell():
    """Sanity converse: degree exactly ell must survive, = ell! * leading coef."""
    grid = np.arange(200, dtype=float)
    for ell in range(1, 7):
        a = grid**ell
        vals, _ = discrete_derivative(a, delta=1.0, ell=ell)
        expected = float(math.factorial(ell))
        assert np.allclose(vals, expected), f"ell={ell}: got {vals[:3]}"


# --- Check 2: clean step peaks at the true index under align="center" -------
#
# Ground truth must be built analytically. Writing counts = cumsum(rates) with
# rates[J] the first elevated bin puts the elevated *interval* at (J-1, J]
# under the binned_counts convention, i.e. the change is at J-1, not J.
# Instead use the exact cumulative of a rate that jumps at time J:
#
#     N(i) = B*i + A*max(0, i - J)
#
# The ell-th difference of this piecewise-linear kink is A * Delta^ell ramp(j-J),
# which is supported on j in [J-ell, J-1] with binomial coefficients. Its
# largest-magnitude entry sits at j = J - ceil(ell/2), so the stencil centre
# j + ell/2 lands within half a bin of J for every ell, while the legacy label
# j + ell - 1 drifts by floor((ell-2)/2).

def _kinked_counts(n=140, J=60, B=1.0, A=100.0):
    i = np.arange(n, dtype=float)
    return B * i + A * np.maximum(0.0, i - J)


def test_step_peaks_at_true_index_center():
    """A pure rate jump at time J, for ell = 1..8, delta = 1."""
    J = 60
    counts = _kinked_counts(J=J)
    for ell in range(1, 9):
        vals, ts = discrete_derivative(counts, delta=1.0, ell=ell, align="center")
        peak = ts[np.argmax(np.abs(vals))]
        # centre labels land on half-integers for odd ell; allow half a bin
        assert abs(peak - J) <= 0.5, f"ell={ell}: peak at {peak}, true {J}"


def test_legacy_alignment_drifts_and_center_does_not():
    """Quantifies the bias that align='center' removes (defect P7).

    Expected offsets, ell = 1..8:
        center: +.5, 0, -.5, 0, -.5, 0, -.5, 0     (bounded, no drift)
        legacy:   0, 0,   0, 1,   1, 2,   2, 3     (drifts by floor((ell-2)/2))
    """
    J = 60
    counts = _kinked_counts(J=J)
    legacy_off, center_off = [], []
    for ell in range(1, 9):
        v, t_leg = discrete_derivative(counts, 1.0, ell, align="legacy")
        _, t_cen = discrete_derivative(counts, 1.0, ell, align="center")
        i = int(np.argmax(np.abs(v)))
        legacy_off.append(t_leg[i] - J)
        center_off.append(t_cen[i] - J)
    legacy_off = np.array(legacy_off)
    center_off = np.array(center_off)

    expected_legacy = np.array([max(0, (ell - 2) // 2) for ell in range(1, 9)],
                               dtype=float)
    assert np.array_equal(legacy_off, expected_legacy), (
        f"legacy offsets {legacy_off}, expected {expected_legacy}"
    )
    assert np.abs(center_off).max() <= 0.5, center_off
    # and the drift is real, not noise
    assert legacy_off[-1] - legacy_off[0] >= 3.0, legacy_off


# --- Check 3: legacy alignment reproduces the notebook exactly --------------

def test_matches_legacy_loop_exactly():
    """discrete_derivative(align='legacy') == the notebook loop, on its valid range.

    Covers stride=1 (simulations) and stride>1 (the COVID day-stride path).
    """
    rng = np.random.default_rng(1)
    counts = np.cumsum(rng.poisson(50, size=300)).astype(float)
    for ell in range(1, 8):
        for stride in (1, 2, 3, 7):
            new_v, new_t = discrete_derivative(
                counts, delta=1.0, ell=ell, stride=stride, align="legacy"
            )
            old = derivative_legacy_loop(counts, 1.0, ell, stride=stride)
            # notebook stores value for stencil [t-(ell-1)s, t+s] at index t;
            # our legacy timestamp is exactly that t (times delta=1).
            idx = new_t.astype(int)
            old_v = np.array([old[i] for i in idx])
            assert np.allclose(new_v, old_v), (
                f"ell={ell} stride={stride}: max diff "
                f"{np.abs(new_v - old_v).max():.3e}"
            )


def test_legacy_loop_offbyone_is_real():
    """Documents P8: the notebook loop's first iteration reads a[-1].

    Not a claim about our implementation -- it pins the defect so the port is
    known to differ deliberately.
    """
    counts = np.arange(50, dtype=float)
    ell, stride = 1, 1
    start = (ell - 1) * stride - 1
    assert start == -1, "expected the off-by-one start index for ell=1, stride=1"
    old = derivative_legacy_loop(counts, 1.0, ell, stride=stride)
    # index -1 gets written by the wrapped first iteration
    assert old[-1] != 0.0, "expected garbage written at the wrapped index"


# --- Check 4: vectorized == naive definition -------------------------------

def test_convolution_matches_direct_definition():
    """Independent re-derivation from the summation formula, random input."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        n = int(rng.integers(40, 200))
        a = rng.normal(size=n) * 100
        ell = int(rng.integers(1, 9))
        stride = int(rng.integers(1, 4))
        if n <= ell * stride:
            continue
        vals, _ = discrete_derivative(a, 1.0, ell, stride=stride)
        m = n - ell * stride
        direct = np.zeros(m)
        for j in range(m):
            s = 0.0
            for p in range(ell + 1):
                s += (-1.0) ** (ell - p) * comb(ell, p) * a[j + p * stride]
            direct[j] = s
        assert np.allclose(vals, direct), f"ell={ell} stride={stride}"


def test_kernel_alternates_and_sums_to_zero():
    for ell in range(1, 10):
        w = stencil_kernel(ell)
        assert w.size == ell + 1
        assert abs(w.sum()) < 1e-9, f"ell={ell}: sum {w.sum()}"
        assert w[-1] == 1.0


# --- Check 5: normalization and binning ------------------------------------

def test_normalize_divides_by_delta():
    rng = np.random.default_rng(3)
    a = np.cumsum(rng.poisson(20, size=100)).astype(float)
    for delta in (0.1, 0.5, 2.0):
        raw, _ = discrete_derivative(a, delta, 3, normalize=False)
        nrm, _ = discrete_derivative(a, delta, 3, normalize=True)
        assert np.allclose(nrm, raw / delta)


def test_binning_counts_events_at_or_before_grid_time():
    times = np.array([0.05, 0.15, 0.25, 0.95])
    counts, grid = binned_counts(times, delta=0.1, t_max=1.0)
    assert grid[0] == 0.0 and np.isclose(grid[1], 0.1)
    assert counts[0] == 0          # nothing at or before t=0
    assert counts[1] == 1          # 0.05
    assert counts[2] == 2          # 0.05, 0.15
    assert counts[-1] == 4


def test_first_derivative_of_counts_recovers_bin_occupancy():
    rng = np.random.default_rng(4)
    times = np.sort(rng.uniform(0, 10, size=5000))
    counts, _ = binned_counts(times, delta=0.5, t_max=10.0)
    d1, _ = discrete_derivative(counts, 0.5, 1)
    assert np.allclose(d1, np.diff(counts))
    assert d1.sum() == counts[-1] - counts[0]


def test_short_input_returns_empty():
    for ell in (1, 5):
        v, t = discrete_derivative(np.ones(ell), 1.0, ell)
        assert v.size == 0 and t.size == 0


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
