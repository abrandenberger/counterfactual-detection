"""SI-process simulators.

Ported from data_generation_files/sim_dense_subgraph.ipynb (clique injection)
and superspreaders_v2/tree_simulations.py (trees), with two changes:

  * every simulator takes an explicit `rng`, so results are reproducible.
    Neither source repo seeds anything -- `np.random.seed` appears nowhere and
    the one `seed=` parameter (sis_superspreaders.simulate_sis) is never passed.
  * `simulate_tree_bulk` can build an independent tree per trial. The original
    `simulate_tree_v2` builds ONE tree and re-randomizes only which last-layer
    vertex is the super-spreader, so trials share a background epidemic and
    main.tex:394's "200 independent simulations" does not describe them.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

__all__ = [
    "CliqueRun",
    "SeirRun",
    "generate_base_graph",
    "simulate_seir_hub",
    "simulate_si_hub",
    "simulate_clique_bulk",
    "simulate_flat_jump",
    "simulate_inhomogeneous_poisson",
    "simulate_sine_jump",
    "simulate_si_clique",
    "simulate_tree",
    "simulate_tree_bulk",
    "simulate_ramp_jump",
    "simulate_trend_jump",
]


# ---------------------------------------------------------------- G(n,p) ----

def generate_base_graph(n: int, d: int = 3, rng: np.random.Generator | None = None):
    """LCC of G(n, d/n) as an adjacency dict."""
    rng = rng or np.random.default_rng()
    seed = int(rng.integers(0, 2**31 - 1))
    g_raw = nx.fast_gnp_random_graph(n, d / n, seed=seed)
    if len(g_raw) == 0:
        return nx.to_dict_of_lists(g_raw)
    largest = max(nx.connected_components(g_raw), key=len)
    return nx.to_dict_of_lists(g_raw.subgraph(largest))


def simulate_si_clique(
    adj: dict,
    event_time: float,
    k_size: int = 50,
    clique_duration: float = float("inf"),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """SI first-passage on `adj`, with a clique injected at `event_time`.

    A clique on `k_size` random nodes is added at `event_time` and removed at
    `event_time + clique_duration`. Returns sorted infection times.

    Faithful port of `simulate_si_dense_subgraph_reuse`; only the RNG is
    threaded through.
    """
    rng = rng or np.random.default_rng()
    nodes = list(adj.keys())
    seed_node = nodes[int(rng.integers(len(nodes)))]

    min_times = {node: float("inf") for node in nodes}
    min_times[seed_node] = 0.0
    pq: list = [(0.0, seed_node)]
    heapq.heappush(pq, (event_time, "STRUCTURAL_EVENT"))

    clique_end = event_time + clique_duration
    clique_nodes: set = set()
    clique_active = False

    while pq:
        current_time, u = heapq.heappop(pq)

        if u == "STRUCTURAL_EVENT":
            chosen = rng.choice(np.asarray(nodes), size=k_size, replace=False)
            clique_nodes = set(chosen.tolist())
            clique_active = True
            already = [x for x in clique_nodes if min_times[x] <= current_time]
            for _u in already:
                for v in clique_nodes:
                    if v == _u or min_times[v] <= current_time:
                        continue
                    arrival = current_time + rng.exponential(1.0)
                    if arrival < clique_end and arrival < min_times[v]:
                        min_times[v] = arrival
                        heapq.heappush(pq, (arrival, v))
            continue

        if current_time > min_times[u]:
            continue

        for v in adj[u]:
            new_time = current_time + rng.exponential(1.0)
            if new_time < min_times[v]:
                min_times[v] = new_time
                heapq.heappush(pq, (new_time, v))

        if clique_active and (u in clique_nodes):
            if current_time >= clique_end:
                clique_active = False
                continue
            for v in clique_nodes:
                if v == u:
                    continue
                arrival = current_time + rng.exponential(1.0)
                if arrival < clique_end and arrival < min_times[v]:
                    min_times[v] = arrival
                    heapq.heappush(pq, (arrival, v))

    return np.sort(np.array([t for t in min_times.values() if t != float("inf")]))


@dataclass
class CliqueRun:
    times: list = field(default_factory=list)
    event_times: list = field(default_factory=list)
    n: int = 0
    k_clique: int = 0
    clique_duration: float = float("inf")
    num_graphs: int = 0


def simulate_clique_bulk(
    n: int,
    num_trials: int,
    event_time: float,
    k_clique: int = 50,
    clique_duration: float = float("inf"),
    *,
    graphs_per_trials: int = 10,
    seed: int = 0,
) -> CliqueRun:
    """`num_trials` clique runs, reusing one base graph per `graphs_per_trials`.

    Matches `simulate_clique_bulk_safe` (the `heatmaps5-*` series per
    data_generation_files/exp_log.md), which uses `num_trials // 10` graphs.
    """
    rng = np.random.default_rng(seed)
    num_graphs = max(1, num_trials // graphs_per_trials)
    graphs = [generate_base_graph(n, rng=rng) for _ in range(num_graphs)]

    times, events = [], []
    for i in range(num_trials):
        t = simulate_si_clique(
            graphs[i % num_graphs], event_time, k_clique, clique_duration, rng=rng
        )
        times.append(t)
        events.append(event_time)
    return CliqueRun(times, events, n, k_clique, clique_duration, num_graphs)


# ----------------------------------------------------------------- trees ----

def _grow_tree(h: int, d: int, rng: np.random.Generator):
    """Layer-by-layer SI first-passage times on a balanced d-ary tree.

    Vectorized: one exponential draw per layer rather than per edge. At h=18
    that is 18 numpy calls instead of ~524,000 Python-level calls.
    """
    layers = [np.array([0.0])]
    last = layers[0]
    for _ in range(h):
        last = np.repeat(last, d) + rng.exponential(1.0, size=last.size * d)
        layers.append(last)
    return np.concatenate(layers), last


def simulate_tree(h: int, D: int, d: int = 2, rng: np.random.Generator | None = None):
    """SI on a balanced d-ary tree of height h with one degree-D vertex.

    Returns (sorted infection times, super-spreader infection time).

    Unlike data_generation_files/tree_simulations.ipynb, the super-spreader
    time is the actual infection time of the chosen last-layer vertex; that
    notebook hardcodes `ss_time = 18` (and 17 in superspreaders_v2's copy),
    discarding the computed value.
    """
    rng = rng or np.random.default_rng()
    all_times, last_layer = _grow_tree(h, d, rng)
    ss_time = float(last_layer[int(rng.integers(last_layer.size))])
    extra = ss_time + rng.exponential(1.0, size=D)
    return np.sort(np.concatenate([all_times, extra])), ss_time


def simulate_tree_bulk(
    h: int,
    D: int,
    d: int = 2,
    num_trials: int = 10,
    *,
    independent_trees: bool = True,
    seed: int = 0,
):
    """`num_trials` tree runs.

    independent_trees=True
        A fresh tree per trial -- genuinely independent simulations.
    independent_trees=False
        One tree, re-randomizing only which last-layer vertex is the
        super-spreader. Reproduces `simulate_tree_v2`.
    """
    rng = np.random.default_rng(seed)
    times, ss = [], []

    if independent_trees:
        for _ in range(num_trials):
            t, s = simulate_tree(h, D, d, rng=rng)
            times.append(t)
            ss.append(s)
        return times, ss

    base_arr, last_layer = _grow_tree(h, d, rng)
    for _ in range(num_trials):
        s = float(last_layer[int(rng.integers(last_layer.size))])
        extra = s + rng.exponential(1.0, size=D)
        times.append(np.sort(np.concatenate([base_arr, extra])))
        ss.append(s)
    return times, ss


# ------------------------------------------------------------------ SEIR ----
#
# Task B.2 / R1 Q7: a less idealized epidemic. SEIR replaces the SI process of
# the rest of the paper, with a single high-degree vertex rather than a clique
# injection -- the super-spreader structure of `simulate_tree`.
#
# The substrate is a random graph, NOT the paper's binary tree, and the
# comparison has to be made on that same substrate. A tree has exactly one
# path from the root to each vertex, so under SEIR a layer-h vertex is reached
# with probability (beta/(beta+gamma))^h -- 7e-4 at h=18, gamma=0.5. The
# tree's last-layer super-spreader is then almost never infected, and there is
# no background epidemic to detect it against; SEIR on the tree only works
# when gamma is so small that it is SI in all but name. So the SI control is
# `simulate_si_hub` on the identical graph, NOT `simulate_tree`: comparing SEIR
# on G(n,p) with SI on the tree changes the process and the graph at once.
#
# SEIR breaks three assumptions the paper's theory rests on, each nameable:
#   1. Recovery breaks the monotone front that main.tex:540-546's lambda(t) =
#      front-size argument depends on. That argument is SI-specific.
#   2. Susceptible depletion curves the baseline: N(t) becomes S-shaped rather
#      than growing, which is the regime the higher-ell machinery exists for.
#      So SEIR is a TEST of the central claim, not merely a harder setting.
#   3. The latent period separates infection from observation.
#
# ALGORITHM. Not the Gillespie loop of superspreaders_v2/sis_superspreaders.py,
# which rebuilds the S-I edge list every event (O(E) per event, unusable at
# n = 200 000). SEIR is non-recurrent -- each node is infected at most once --
# so the edge-based first-passage construction applies: when u becomes
# infectious it draws one transmission time per neighbour and one recovery
# time, and a transmission lands only if it beats the recovery. That is the
# whole process in a single O(E log E) pass. (This is the `fast_SIR`
# construction of Kiss-Miller-Simon, with a latent stage added.)
#
# A CONSEQUENCE WORTH REPORTING: recovery does not merely cap a
# super-spreader's reach, it makes it wildly variable.
#
# The naive guess is Binomial(D, beta/(beta+gamma)) -- each neighbour infected
# iff its Exp(beta) transmission beats an Exp(gamma) recovery. That is WRONG,
# and measurably so (observed sd at D=1000 is ~300, not the ~15 that Binomial
# predicts). A node draws ONE infectious period R ~ Exp(gamma), SHARED across
# all its neighbours, so conditional on R the count is Binomial(D, 1-e^{-beta R})
# and the shared R dominates. Marginally,
#
#     secondary / D  ->  Beta(1, gamma/beta)
#
# since P(1-e^{-beta R} <= u) = 1 - (1-u)^{gamma/beta}. The mean is still
# beta/(beta+gamma), but the standard deviation is a fixed FRACTION of D
# (0.298 at gamma/beta = 0.5), not O(sqrt(D)).
#
# So under SEIR the nominal degree D no longer determines the event size: a
# degree-D hub produces a burst spread over essentially the whole range
# [0, D]. This is a sharper answer to R1 Q7 than a constant attenuation
# factor, because it means the paper's tree model -- where a degree-D vertex
# deterministically yields D secondary cases -- overstates how well the
# super-spreader's *strength* is pinned down by its degree.

@dataclass
class SeirRun:
    exposure_times: np.ndarray      # S->E, the paper's convention (default)
    onset_times: np.ndarray         # E->I, what surveillance actually sees
    hub_onset: float                # t*: when the hub starts transmitting
    hub_exposure: float
    hub_secondary: int              # realized secondary cases from the hub
    hub_degree: int
    n_infected: int
    hub_node: int = -1              # lets paired SI/SEIR runs prove they share a hub


def simulate_seir_hub(
    n: int,
    hub_degree: int,
    *,
    d: float = 3.0,
    beta: float = 1.0,
    gamma: float = 0.5,
    sigma: float = 1.0,
    t_max: float = float("inf"),
    n_seeds: int = 5,
    min_outbreak: float = 0.05,
    max_attempts: int = 50,
    rng: np.random.Generator | None = None,
) -> SeirRun:
    """SEIR on G(n, d/n) with one grafted degree-`hub_degree` vertex.

    Parameters
    ----------
    beta, gamma, sigma
        Per-edge transmission rate, recovery rate, and E->I rate. `beta=1`
        matches the SI runs (mean transmission time 1) so the time axes are
        comparable. `sigma=inf` removes the latent stage, giving SIR as a free
        special case rather than a separate simulator; `gamma=0` as well gives
        SI (see `simulate_si_hub`).
        R0 ~ d * beta/(beta+gamma).

    PAIRING. The graph, the hub, and the first attempt's initial seeds are
    drawn from `rng` before any process randomness, so an SEIR call and an SI
    call given generators with the same seed share all three. Only the process
    then differs -- the comparison the SI/SEIR question actually needs.
    (An SEIR restart after extinction redraws the seeds, never the graph or hub.)

    The hub's `hub_degree` neighbours are FRESH leaf nodes attached only to it,
    mirroring `simulate_tree`, where the super-spreader's D extra infections
    are new vertices rather than a re-wiring of the existing graph. This keeps
    the background epidemic unchanged by the hub's presence, so the hub is a
    pure addition -- which is what makes `hub_degree=0` a clean negative
    control.

    `t*` is the hub's INFECTIOUS-ONSET time, the analogue of `simulate_tree`'s
    `ss_time`: the moment the burst begins.

    `n_seeds` / `min_outbreak`
        Unlike SI, SEIR goes extinct with substantial probability -- at
        R0 = d*beta/(beta+gamma) = 2 the branching-process extinction
        probability is ~20%, and a run that dies before reaching the hub has
        no change point to find at all. The run is therefore restarted until
        at least `min_outbreak * n` nodes are infected AND the hub is among
        them. This conditions on a major outbreak, which is the standard
        convention and must be stated: reported error rates are conditional on
        the epidemic taking off, not marginal over extinction.
        `min_outbreak=0` disables the conditioning.
    """
    rng = rng or np.random.default_rng()
    adj = generate_base_graph(n, d, rng=rng)
    nodes = list(adj.keys())
    if not nodes:
        return SeirRun(np.empty(0), np.empty(0), np.nan, np.nan, 0, hub_degree, 0)

    # Graft the hub's private leaves. Negative ids cannot collide with G(n,p)'s.
    hub = nodes[int(rng.integers(len(nodes)))]
    adj = {k: list(v) for k, v in adj.items()}
    leaves = [-(i + 1) for i in range(hub_degree)]
    for leaf in leaves:
        adj[leaf] = [hub]
    adj[hub] = list(adj[hub]) + leaves

    for _attempt in range(max_attempts):
        run = _seir_once(adj, hub, nodes, beta, gamma, sigma, t_max, n_seeds,
                         hub_degree, rng)
        if min_outbreak <= 0:
            return run
        if run.n_infected >= min_outbreak * len(nodes) and np.isfinite(run.hub_onset):
            return run
    raise RuntimeError(
        f"no major outbreak in {max_attempts} attempts (n={n}, d={d}, "
        f"beta={beta}, gamma={gamma}); R0 ~ {d * beta / (beta + gamma):.2f}")


def _seir_once(adj, hub, nodes, beta, gamma, sigma, t_max, n_seeds,
               hub_degree, rng) -> SeirRun:
    INF = float("inf")
    exposed_at: dict = {}
    onset_at: dict = {}
    hub_secondary = 0

    seeds = rng.choice(np.asarray(nodes), size=min(n_seeds, len(nodes)),
                       replace=False)
    pq: list = [(0.0, int(s), None) for s in seeds]
    heapq.heapify(pq)
    while pq:
        t_exp, u, src = heapq.heappop(pq)
        if u in exposed_at or t_exp > t_max:
            continue
        exposed_at[u] = t_exp
        if src == hub:
            hub_secondary += 1

        latent = 0.0 if sigma == INF else rng.exponential(1.0 / sigma)
        t_on = t_exp + latent
        onset_at[u] = t_on

        # One infectious period, SHARED by all of u's neighbours; a transmission
        # lands only if it beats it. The sharing is what makes the hub's reach
        # D*Beta(1, gamma/beta) rather than Binomial (see the block comment).
        # gamma=0 is SI: never recovers, every transmission lands.
        recover_after = INF if gamma == 0 else rng.exponential(1.0 / gamma)
        nbrs = adj[u]
        if not nbrs:
            continue
        gaps = rng.exponential(1.0 / beta, size=len(nbrs))
        for v, gap in zip(nbrs, gaps):
            if gap < recover_after and v not in exposed_at:
                heapq.heappush(pq, (t_on + gap, v, u))

    return SeirRun(
        exposure_times=np.sort(np.fromiter(exposed_at.values(), float, len(exposed_at))),
        onset_times=np.sort(np.fromiter(onset_at.values(), float, len(onset_at))),
        hub_onset=float(onset_at.get(hub, np.nan)),
        hub_exposure=float(exposed_at.get(hub, np.nan)),
        hub_secondary=hub_secondary,
        hub_degree=hub_degree,
        n_infected=len(exposed_at),
        hub_node=int(hub),
    )


def simulate_si_hub(
    n: int,
    hub_degree: int,
    *,
    d: float = 3.0,
    beta: float = 1.0,
    n_seeds: int = 5,
    rng: np.random.Generator | None = None,
) -> SeirRun:
    """SI on G(n, d/n) with the same grafted hub: the control for SEIR.

    No latent stage (`sigma=inf`) and no recovery (`gamma=0`), so every
    transmission lands and the hub infects all `hub_degree` of its leaves,
    each at hub time + Exp(beta) -- exactly `simulate_tree`'s super-spreader,
    on a random graph instead of a tree.

    Given a generator with the same seed as a `simulate_seir_hub` call (and the
    same `n`, `d`, `n_seeds`), it builds the identical graph and hub and starts
    from the identical seeds, so the pair differs ONLY in the process. SI never
    goes extinct on a connected graph, so no outbreak conditioning is needed.
    """
    return simulate_seir_hub(
        n, hub_degree, d=d, beta=beta, gamma=0.0, sigma=float("inf"),
        n_seeds=n_seeds, min_outbreak=0.0, rng=rng,
    )


# ------------------------------------------------------- synthetic Poisson ----
#
# Task A settings 1 and 2: lambda(t) = B*x(t) + A*y(t-t*)*1(t>=t*), the model
# of main.tex eq. (1). We take y == 1 (an immediate, permanent step up to a new
# constant rate) rather than the paper's illustrative transient-blip example
# at main.tex:168 (a bump lasting exactly one time unit) -- the permanent-step
# form is what Theorem 1 actually governs, and it is what a CUSUM/GLR baseline
# is designed for, which is the point of the comparison.
#
# Setting 1 (x == 1, flat baseline) is simulated exactly: two homogeneous
# segments, each generated by the standard "conditional uniform" construction
# (event count ~ Poisson(rate*duration), times ~ sorted Uniform on the segment)
# rather than a sequential loop of exponential increments -- exact, and
# vectorized so it costs one Poisson draw and one sort per segment regardless
# of B.
#
# Setting 2 (x(t) = 1 + sin(t), non-stationary baseline) has no closed-form
# inverse, so it uses thinning (accept/reject against a rate_max envelope),
# vectorized the same way: propose a homogeneous PP at rate_max, keep each
# candidate w.p. lambda(t)/rate_max.

def _simulate_homogeneous(rate: float, t0: float, t1: float, rng: np.random.Generator) -> np.ndarray:
    """Exact homogeneous Poisson process on [t0, t1)."""
    duration = t1 - t0
    if duration <= 0 or rate <= 0:
        return np.empty(0)
    n = rng.poisson(rate * duration)
    return t0 + np.sort(rng.uniform(0.0, duration, size=n))


def _thin(rate_fn, rate_max: float, t0: float, t1: float, rng: np.random.Generator) -> np.ndarray:
    """Inhomogeneous Poisson process on [t0, t1) via thinning against rate_max.

    `rate_max` must upper-bound `rate_fn` on [t0, t1); not checked here.
    """
    duration = t1 - t0
    if duration <= 0 or rate_max <= 0:
        return np.empty(0)
    n = rng.poisson(rate_max * duration)
    if n == 0:
        return np.empty(0)
    cand = t0 + np.sort(rng.uniform(0.0, duration, size=n))
    accept_p = np.clip(rate_fn(cand) / rate_max, 0.0, 1.0)
    keep = rng.uniform(0.0, 1.0, size=n) < accept_p
    return cand[keep]


def simulate_inhomogeneous_poisson(
    rate_fn, rate_max: float, T: float, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """General-purpose thinning simulator on [0, T] for an arbitrary rate_fn.

    `rate_fn` must be vectorized (accept and return an array of times/rates)
    and bounded above by `rate_max` on [0, T].
    """
    rng = rng or np.random.default_rng()
    return _thin(rate_fn, rate_max, 0.0, T, rng)


def simulate_flat_jump(
    B: float, A: float, t_star: float, T: float, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Exact: lambda(t) = B + A*1(t>=t_star) on [0, T]. Setting 1 (CUSUM's home ground)."""
    rng = rng or np.random.default_rng()
    pre = _simulate_homogeneous(B, 0.0, t_star, rng)
    post = _simulate_homogeneous(B + A, t_star, T, rng)
    return np.sort(np.concatenate([pre, post]))


def simulate_sine_jump(
    B: float, A: float, t_star: float, T: float, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Thinning: lambda(t) = B*(1+sin(t)) + A*1(t>=t_star) on [0, T].

    NOTE (Task A dead end, kept for the record and for cpd/compare.py's dead
    ends #1-2): a PERIODIC non-stationary baseline is a poor test of
    "non-stationarity" for a benchmark comparison. A window comparable to or
    longer than the period nearly averages sin(t) to zero, so windowed_glr
    gets BETTER as the oscillation speeds up; meanwhile a k-th finite
    difference of sin(freq*t) scales as freq^k, so the derivative detector
    gets WORSE. Both are artifacts of periodicity, not of non-stationarity.
    `simulate_trend_jump` (monotonic, non-periodic) replaced this as Task A's
    setting 2. Retained here as a working, correctly-thinned simulator, not as
    the recommended non-stationary test case.
    """
    rng = rng or np.random.default_rng()
    pre = _thin(lambda t: B * (1.0 + np.sin(t)), 2.0 * B, 0.0, t_star, rng)
    post = _thin(lambda t: B * (1.0 + np.sin(t)) + A, 2.0 * B + A, t_star, T, rng)
    return np.sort(np.concatenate([pre, post]))


def simulate_trend_jump(
    B: float, A: float, c: float, t_star: float, T: float, *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Thinning: lambda(t) = B*(1 + c*(t/T)^2) + A*1(t>=t_star) on [0, T].

    Task A's setting 2, replacing simulate_sine_jump (see its docstring for
    why). A monotonic quadratic trend, matching main.tex Section 2.2's own
    illustrative example ("the curvature of the rate masks its effect in the
    second derivative... the mean shift no longer tells the full story"):
    curving rather than periodic, so no window choice can average it away,
    and the CUMULATIVE count is an exact cubic polynomial in t -- finite
    polynomial degree, respecting the theory's bounded-derivative assumption,
    unlike an unboundedly-oscillating baseline.

    `c` controls how much the baseline grows over the window: rate at T is
    B*(1+c). Keep c modest (~0.5-1.5): large c (tried during development,
    c=3-6) makes the baseline's own rate swing widely within one series
    (e.g. 500 -> 2000+), and Poisson noise scales with the LOCAL rate, so a
    fixed-size jump A becomes comparatively tiny wherever the trend has
    pushed the local rate far above B -- a heteroscedasticity artifact of the
    parameterization, not a property of "curvature" being hard to remove.
    """
    rng = rng or np.random.default_rng()

    def x(t):
        return 1.0 + c * (t / T) ** 2

    pre = _thin(lambda t: B * x(t), B * x(t_star) * 1.05, 0.0, t_star, rng)
    post = _thin(lambda t: B * x(t) + A, (B * x(T) + A) * 1.05, t_star, T, rng)
    return np.sort(np.concatenate([pre, post]))


def simulate_ramp_jump(
    B: float, A: float, w: float, t_star: float, T: float, *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Rate ramps LINEARLY from B to B+A over a window of width `w`:

        lambda(t) = B + A * clip((t - t_star)/w, 0, 1)

    `w = 0` recovers the abrupt step of `simulate_flat_jump` exactly, so a
    sweep over `w` isolates transition *width* while holding the total rate
    change `A` fixed -- the controlled version of Task E's question (R1 Q12,
    gradual rather than abrupt transitions).

    Note what a ramp is, structurally: for `w > 0` the RATE is continuous,
    and it is the rate's *derivative* that jumps -- twice, once at `t_star`
    (0 -> A/w) and once at `t_star + w` (A/w -> 0). So a gradual transition
    is not a smeared single change point; it is a pair of weaker,
    higher-order ones. That is the root of the limitation this task
    documents.

    Simulated exactly outside the ramp (homogeneous segments) and by
    thinning inside it, so cost does not grow with `w`.
    """
    rng = rng or np.random.default_rng()
    if w <= 0:
        return simulate_flat_jump(B, A, t_star, T, rng=rng)

    t_end = min(t_star + w, T)
    pre = _simulate_homogeneous(B, 0.0, t_star, rng)
    mid = _thin(
        lambda t: B + A * np.clip((t - t_star) / w, 0.0, 1.0),
        B + A, t_star, t_end, rng,
    )
    post = _simulate_homogeneous(B + A, t_end, T, rng)
    return np.sort(np.concatenate([pre, mid, post]))
