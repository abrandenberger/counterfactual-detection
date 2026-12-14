"""Verification for the SI control on the SEIR substrate (Task B.2).

The load-bearing test is the pairing one: the SI/SEIR comparison is only a
controlled comparison if both processes run on the same graph with the same
hub. The first version of that comparison used SI on the paper's tree instead,
which changed process and graph at once.
"""

from __future__ import annotations

import numpy as np

from cpd.simulate import simulate_seir_hub, simulate_si_hub


def test_si_and_seir_share_graph_and_hub_under_the_same_seed():
    for s in range(6):
        seir = simulate_seir_hub(10_000, 300, rng=np.random.default_rng(s))
        si = simulate_si_hub(10_000, 300, rng=np.random.default_rng(s))
        assert seir.hub_node == si.hub_node >= 0


def test_si_hub_reaches_every_leaf():
    """No recovery, so the hub's reach is exactly D -- the tree model's
    deterministic super-spreader, unlike SEIR's D*Beta(1, gamma/beta)."""
    D = 500
    for s in range(4):
        r = simulate_si_hub(10_000, D, rng=np.random.default_rng(10 + s))
        # D private leaves, plus at most the hub's few G(n, 3/n) neighbours
        assert 0 <= r.hub_secondary - D <= 30


def test_si_has_no_latent_stage():
    r = simulate_si_hub(10_000, 200, rng=np.random.default_rng(20))
    assert np.array_equal(r.onset_times, r.exposure_times)
    assert r.hub_onset == r.hub_exposure


def test_si_infects_the_whole_giant_component():
    """G(n, 3/n) has a giant component of ~94% of nodes; SI reaches all of it."""
    n = 20_000
    r = simulate_si_hub(n, 0, rng=np.random.default_rng(21))
    assert r.n_infected > 0.9 * n


def test_si_never_needs_outbreak_conditioning():
    r = simulate_si_hub(5_000, 100, rng=np.random.default_rng(22))
    assert np.isfinite(r.hub_onset)
