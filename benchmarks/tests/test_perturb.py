"""Verification for the observation-model operators (Task B.0).

The zero-strength identity tests are the load-bearing ones: every Task B sweep
is a paired comparison against an unperturbed arm, so if the operators are not
*bitwise* transparent at zero strength the baseline is not the cached result.
"""

from __future__ import annotations

import numpy as np
import pytest

from cpd.perturb import (
    DOW_SOUTH_DAKOTA,
    bin_thin,
    day_of_week,
    dow_deferral_rates,
    gamma_from_mean_cv,
    observe,
    reporting_delay,
    under_report,
)


@pytest.fixture
def times():
    rng = np.random.default_rng(0)
    return np.sort(rng.uniform(0.0, 140.0, size=20_000))


# ------------------------------------------------ zero-strength identity ----

def test_every_operator_is_bitwise_identity_at_zero_strength(times):
    assert np.array_equal(reporting_delay(times, mean=0.0), times)
    assert np.array_equal(under_report(times, q=1.0), times)
    assert np.array_equal(bin_thin(times, 1.0, q_bar=1.0, rho=0.0), times)
    assert np.array_equal(day_of_week(times, strength=0.0), times)
    assert np.array_equal(observe(times), times)


def test_identity_operators_do_not_consume_rng(times):
    """An unperturbed arm must not perturb the rng stream either."""
    rng = np.random.default_rng(7)
    observe(times, rng=rng)
    assert rng.random() == np.random.default_rng(7).random()


def test_operators_return_copies_not_views(times):
    out = under_report(times, q=1.0)
    out[0] = -999.0
    assert times[0] != -999.0


# --------------------------------------------------------- reporting delay ----

def test_gamma_from_mean_cv_roundtrip():
    for mean, cv in [(1.0, 1.0), (3.0, 0.73), (7.3, 0.5)]:
        k, theta = gamma_from_mean_cv(mean, cv)
        assert k * theta == pytest.approx(mean)
        assert np.sqrt(k * theta**2) / (k * theta) == pytest.approx(cv)


def test_gamma_cv_one_is_the_exponential():
    k, theta = gamma_from_mean_cv(2.5, 1.0)
    assert k == pytest.approx(1.0)
    assert theta == pytest.approx(2.5)


def test_delay_realizes_requested_mean_and_cv(times):
    rng = np.random.default_rng(1)
    for cv in (0.5, 0.73, 1.0):
        out = reporting_delay(times, mean=4.0, cv=cv, rng=rng)
        assert out.size == times.size
        # i.i.d. delays reorder events, so pair-wise differencing is invalid;
        # the sum is invariant to reordering, so the mean delay still is.
        assert (out.sum() - times.sum()) / times.size == pytest.approx(4.0, rel=0.02)
    # For dispersion, start every event at 0 so the output *is* the delay.
    base = np.zeros(200_000)
    out = reporting_delay(base, mean=4.0, cv=0.5, rng=rng)
    assert out.mean() == pytest.approx(4.0, rel=0.02)
    assert out.std() / out.mean() == pytest.approx(0.5, rel=0.03)


def test_deterministic_delay_is_a_pure_translation(times):
    """cv=0 must shift every event by exactly `mean` and nothing else.

    This is the claim the delay sweep is built on: a known mean delay costs
    nothing, only its dispersion does.
    """
    out = reporting_delay(times, mean=2.5, cv=0.0)
    assert np.allclose(out - times, 2.5)
    assert np.array_equal(np.argsort(out), np.argsort(times))


def test_lognormal_matches_gamma_on_mean_and_cv():
    rng = np.random.default_rng(2)
    base = np.zeros(200_000)
    for cv in (0.5, 1.0):
        ln = reporting_delay(base, 4.0, cv, rng=rng, dist="lognormal")
        assert ln.mean() == pytest.approx(4.0, rel=0.03)
        assert ln.std() / ln.mean() == pytest.approx(cv, rel=0.05)


def test_delay_output_is_sorted(times):
    out = reporting_delay(times, mean=3.0, cv=1.0, rng=np.random.default_rng(3))
    assert np.all(np.diff(out) >= 0)


def test_delay_rejects_bad_arguments(times):
    with pytest.raises(ValueError):
        reporting_delay(times, mean=-1.0)
    with pytest.raises(ValueError):
        reporting_delay(times, mean=1.0, cv=1.0, dist="weibull")


# ---------------------------------------------------------- under-reporting ----

def test_under_report_keeps_the_right_fraction(times):
    rng = np.random.default_rng(4)
    for q in (0.9, 0.5, 0.25, 1.0 / 7.0, 0.05):
        out = under_report(times, q, rng=rng)
        assert out.size / times.size == pytest.approx(q, rel=0.05)


def test_under_report_edge_cases(times):
    assert under_report(times, 0.0).size == 0
    with pytest.raises(ValueError):
        under_report(times, 1.5)


def test_under_report_is_a_subset(times):
    out = under_report(times, 0.5, rng=np.random.default_rng(5))
    assert np.all(np.isin(out, times))


# ------------------------------------------------------------- bin thinning ----

def test_bin_thin_rho_zero_is_iid_under_report(times):
    """rho=0 must be exactly the i.i.d. operator, not merely similar."""
    a = bin_thin(times, 1.0, q_bar=0.5, rho=0.0, rng=np.random.default_rng(6))
    b = under_report(times, 0.5, rng=np.random.default_rng(6))
    assert np.array_equal(a, b)


def test_bin_thin_rho_one_drops_whole_bins(times):
    """rho=1 must be the original 'missing bins' operator: all-or-nothing."""
    delta = 1.0
    out = bin_thin(times, delta, q_bar=0.5, rho=1.0, rng=np.random.default_rng(7))
    kept = np.floor(out / delta).astype(int)
    all_bins = np.floor(times / delta).astype(int)
    for b in np.unique(all_bins):
        n_in = int((all_bins == b).sum())
        n_out = int((kept == b).sum())
        assert n_out in (0, n_in), f"bin {b} partially kept: {n_out}/{n_in}"


def test_bin_thin_mean_keep_rate_is_q_bar_for_every_rho(times):
    rng = np.random.default_rng(8)
    for rho in (0.0, 0.1, 0.25, 0.5, 1.0):
        rates = [
            bin_thin(times, 1.0, q_bar=0.5, rho=rho, rng=rng).size / times.size
            for _ in range(12)
        ]
        assert np.mean(rates) == pytest.approx(0.5, abs=0.03), f"rho={rho}"


def test_bin_thin_variance_grows_with_rho(times):
    """The claim that makes this operator non-redundant with under_report.

    i.i.d. thinning leaves per-bin variance proportional to lambda; a random
    per-bin q adds a Var(q)*lambda^2 term. So at fixed q_bar the dispersion of
    the observed bin counts must increase with rho.
    """
    delta = 1.0
    rng = np.random.default_rng(9)
    edges = np.arange(0.0, 141.0, delta)
    spread = []
    for rho in (0.0, 0.25, 0.5, 1.0):
        v = []
        for _ in range(8):
            out = bin_thin(times, delta, q_bar=0.5, rho=rho, rng=rng)
            counts, _ = np.histogram(out, bins=edges)
            v.append(counts.var() / counts.mean())   # index of dispersion
        spread.append(np.mean(v))
    assert np.all(np.diff(spread) > 0), f"dispersion not monotone in rho: {spread}"


def test_bin_thin_rejects_bad_arguments(times):
    with pytest.raises(ValueError):
        bin_thin(times, 1.0, q_bar=1.2, rho=0.5)
    with pytest.raises(ValueError):
        bin_thin(times, 1.0, q_bar=0.5, rho=2.0)
    with pytest.raises(ValueError):
        bin_thin(times, -1.0, q_bar=0.5, rho=0.5)


# --------------------------------------------------------------- day of week ----

def test_deferral_rates_are_valid_probabilities():
    p = DOW_SOUTH_DAKOTA / DOW_SOUTH_DAKOTA.mean()
    f = dow_deferral_rates(p)
    assert np.all(f >= 0) and np.all(f < 1)


def test_deferral_rates_solve_the_reallocation_exactly():
    """Check the fixed point (1-f_d)(1+g_d) = p_d directly."""
    p = DOW_SOUTH_DAKOTA / DOW_SOUTH_DAKOTA.mean()
    f = dow_deferral_rates(p)
    g = np.zeros(7)
    for _ in range(200):            # iterate the cycle to its fixed point
        g = np.roll(f * (1.0 + g), 1)
    out = (1.0 - f) * (1.0 + g)
    assert np.allclose(out, p, atol=1e-9)


def test_reallocation_reproduces_the_target_weekday_profile():
    """End-to-end: uniform events in, measured profile out."""
    rng = np.random.default_rng(10)
    t = np.sort(rng.uniform(0.0, 7.0 * 400, size=400_000))   # 400 weeks, flat
    out = day_of_week(t, strength=1.0, rng=rng)
    weekday = np.floor(out).astype(int) % 7
    obs = np.bincount(weekday, minlength=7) / (out.size / 7.0)
    want = DOW_SOUTH_DAKOTA / DOW_SOUTH_DAKOTA.mean()
    assert np.allclose(obs, want, atol=0.02), f"got {obs}, want {want}"


def test_reallocation_conserves_the_event_count():
    """The property that makes N(t) still meaningful after the operator."""
    rng = np.random.default_rng(11)
    t = np.sort(rng.uniform(0.0, 700.0, size=50_000))
    out = day_of_week(t, strength=1.0, rng=rng)
    assert out.size == t.size


def test_reallocation_only_moves_events_forward():
    rng = np.random.default_rng(12)
    t = np.sort(rng.uniform(0.0, 700.0, size=20_000))
    out = day_of_week(t, strength=1.0, rng=rng)
    # sorted-vs-sorted: a forward-only shift cannot decrease any order statistic
    assert np.all(out >= t - 1e-12)


def test_thin_mode_loses_events_but_still_hits_the_profile():
    rng = np.random.default_rng(13)
    t = np.sort(rng.uniform(0.0, 7.0 * 400, size=400_000))
    out = day_of_week(t, strength=1.0, mode="thin", rng=rng)
    assert out.size < t.size            # the cost of the naive implementation
    weekday = np.floor(out).astype(int) % 7
    obs = np.bincount(weekday, minlength=7) / (out.size / 7.0)
    want = DOW_SOUTH_DAKOTA / DOW_SOUTH_DAKOTA.mean()
    assert np.allclose(obs, want, atol=0.02)


def test_strength_scales_the_effect_monotonically():
    rng = np.random.default_rng(14)
    t = np.sort(rng.uniform(0.0, 7.0 * 300, size=300_000))
    swings = []
    for s in (0.5, 1.0, 2.0):
        out = day_of_week(t, strength=s, rng=rng)
        c = np.bincount(np.floor(out).astype(int) % 7, minlength=7).astype(float)
        swings.append(c.max() / c.min())
    assert np.all(np.diff(swings) > 0), swings


def test_day_length_sets_the_period():
    """The simulations run in arbitrary units; the artifact must scale."""
    rng = np.random.default_rng(15)
    t = np.sort(rng.uniform(0.0, 7.0 * 200 * 0.25, size=200_000))
    out = day_of_week(t, strength=1.0, day_length=0.25, rng=rng)
    weekday = np.floor(out / 0.25).astype(int) % 7
    obs = np.bincount(weekday, minlength=7) / (out.size / 7.0)
    want = DOW_SOUTH_DAKOTA / DOW_SOUTH_DAKOTA.mean()
    assert np.allclose(obs, want, atol=0.03)


def test_day_of_week_rejects_bad_arguments(times):
    with pytest.raises(ValueError):
        day_of_week(times, profile=np.ones(5))
    with pytest.raises(ValueError):
        day_of_week(times, profile=np.array([1.0] * 6 + [-1.0]))
    with pytest.raises(ValueError):
        day_of_week(times, mode="scale")


# --------------------------------------------------------------- composition ----

def test_observe_applies_operators_in_the_canonical_order(times):
    rng_a = np.random.default_rng(16)
    got = observe(times, q=0.5, delay_mean=2.0, delay_cv=1.0,
                  dow_strength=1.0, bin_delta=1.0, bin_q_bar=0.8,
                  bin_rho=0.3, rng=rng_a)

    rng_b = np.random.default_rng(16)
    want = under_report(times, 0.5, rng=rng_b)
    want = reporting_delay(want, 2.0, 1.0, rng=rng_b)
    want = day_of_week(want, strength=1.0, rng=rng_b)
    want = bin_thin(want, 1.0, 0.8, 0.3, rng=rng_b)

    assert np.array_equal(got, want)


def test_observe_is_reproducible_and_seed_sensitive(times):
    kw = dict(q=0.5, delay_mean=2.0, dow_strength=1.0)
    a = observe(times, rng=np.random.default_rng(17), **kw)
    b = observe(times, rng=np.random.default_rng(17), **kw)
    c = observe(times, rng=np.random.default_rng(18), **kw)
    assert np.array_equal(a, b)
    assert not (a.size == c.size and np.array_equal(a, c))


# ------------------------------------------------- deterministic reallocation ----

def test_deterministic_reallocation_hits_the_profile_and_conserves():
    rng = np.random.default_rng(20)
    t = np.sort(rng.uniform(0.0, 7.0 * 400, size=400_000))
    out = day_of_week(t, strength=1.0, deterministic=True, rng=rng)
    assert out.size == t.size
    obs = np.bincount(np.floor(out).astype(int) % 7, minlength=7) / (out.size / 7.0)
    want = DOW_SOUTH_DAKOTA / DOW_SOUTH_DAKOTA.mean()
    assert np.allclose(obs, want, atol=0.02)


def test_deterministic_reallocation_is_rng_independent():
    """No count randomness: the deferred set is fixed by the input alone."""
    rng = np.random.default_rng(21)
    t = np.sort(rng.uniform(0.0, 700.0, size=20_000))
    a = day_of_week(t, strength=1.0, deterministic=True, rng=np.random.default_rng(1))
    b = day_of_week(t, strength=1.0, deterministic=True, rng=np.random.default_rng(999))
    assert np.array_equal(a, b)
