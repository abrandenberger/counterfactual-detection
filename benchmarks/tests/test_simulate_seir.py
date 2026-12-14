"""Verification for the SEIR hub simulator (Task B.2)."""

from __future__ import annotations

import numpy as np
import pytest

from cpd.simulate import simulate_seir_hub


def test_latent_period_shifts_onset_by_one_over_sigma():
    r = simulate_seir_hub(20_000, 1000, sigma=1.0, rng=np.random.default_rng(0))
    lag = r.onset_times.mean() - r.exposure_times.mean()
    assert lag == pytest.approx(1.0, rel=0.1)


def test_sigma_infinite_removes_the_latent_stage_giving_sir():
    r = simulate_seir_hub(20_000, 1000, sigma=float("inf"),
                          rng=np.random.default_rng(1))
    assert np.array_equal(r.onset_times, r.exposure_times)


def test_hub_reach_is_D_times_beta_over_beta_plus_gamma_on_average():
    rng = np.random.default_rng(2)
    D, beta, gamma = 2000, 1.0, 0.5
    sec = [simulate_seir_hub(20_000, D, beta=beta, gamma=gamma, rng=rng).hub_secondary
           for _ in range(40)]
    assert np.mean(sec) / D == pytest.approx(beta / (beta + gamma), rel=0.1)


def test_hub_reach_is_overdispersed_not_binomial():
    """secondary/D -> Beta(1, gamma/beta), NOT Binomial(D, beta/(beta+gamma)).

    A node draws one infectious period shared across all its neighbours, so
    the spread is a fixed fraction of D rather than O(sqrt(D)).
    """
    rng = np.random.default_rng(3)
    D, beta, gamma = 2000, 1.0, 0.5
    sec = np.array([simulate_seir_hub(20_000, D, beta=beta, gamma=gamma,
                                      rng=rng).hub_secondary for _ in range(60)])
    b = gamma / beta
    want_sd = np.sqrt(1 * b / ((1 + b) ** 2 * (1 + b + 1)))       # Beta(1, b)
    assert (sec / D).std() == pytest.approx(want_sd, rel=0.25)
    binomial_sd = np.sqrt(D * (beta / (beta + gamma)) * (gamma / (beta + gamma))) / D
    assert (sec / D).std() > 5 * binomial_sd


def test_final_size_is_consistent_with_R0():
    """SIR final size solves s = 1 - exp(-R0 s) for R0 = d*beta/(beta+gamma)."""
    from scipy.optimize import brentq
    d, beta, gamma = 3.0, 1.0, 0.5
    R0 = d * beta / (beta + gamma)
    want = brentq(lambda s: 1 - np.exp(-R0 * s) - s, 1e-6, 1 - 1e-9)
    r = simulate_seir_hub(50_000, 0, d=d, beta=beta, gamma=gamma,
                          rng=np.random.default_rng(4))
    assert r.n_infected / 50_000 == pytest.approx(want, rel=0.15)


def test_hub_is_infected_and_onset_follows_exposure():
    r = simulate_seir_hub(20_000, 1000, rng=np.random.default_rng(5))
    assert np.isfinite(r.hub_onset) and np.isfinite(r.hub_exposure)
    assert r.hub_onset >= r.hub_exposure


def test_zero_degree_hub_is_a_valid_negative_control():
    r = simulate_seir_hub(20_000, 0, rng=np.random.default_rng(6))
    assert r.hub_secondary <= 5          # only its handful of G(n,p) neighbours
    assert r.n_infected > 1000


def test_same_seed_reproduces():
    a = simulate_seir_hub(10_000, 500, rng=np.random.default_rng(7))
    b = simulate_seir_hub(10_000, 500, rng=np.random.default_rng(7))
    assert np.array_equal(a.exposure_times, b.exposure_times)
    assert a.hub_onset == b.hub_onset
