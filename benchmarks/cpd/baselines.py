"""Benchmark change-point detectors, for comparison with the discrete-derivative
method (Task A: R1 Q5, R1 Q10, R2 Q5). This class of methods is otherwise
absent from the repo -- neither superspreaders_v2 nor covid_analysis_v2
contains a single CUSUM, GLR, Bayesian, or ruptures call.

Every detector takes identical PER-BIN (non-cumulative) counts on a uniform
grid of width `delta` -- see `bin_events` -- and returns a `DetectionResult`
with a point estimate `t_hat` (the left edge of the bin identified as the
first post-change bin) and wall-clock runtime, so comparisons across methods
are paired within a trial and timings are apples-to-apples.

All localization estimates are OFFLINE (argmax of a statistic over the whole
series, or a forced single ruptures breakpoint), matching how the paper's own
method is evaluated in Section 3 ("we estimate the change-point ... by
outputting the peak location instead of a thresholded value").

    cusum_oracle     Two-segment Poisson MLE with TRUE (or, for a non-stationary
                     baseline, time-averaged) pre/post rates supplied. This is
                     the localization estimator classical CUSUM's stopping rule
                     targets -- CUSUM's best achievable performance, so the
                     comparison is not handicapped by threshold tuning.
    cusum_practical  Standard SPC-style one-sided CUSUM: pre-change rate
                     estimated from a trailing window (adapts to drift, but
                     assumes local stationarity), allowance k = k_sigma*sqrt(rate)
                     -- the same "noise-scale calibration" idea as the paper's
                     own online threshold h(t) = C*sqrt(|N(t)-N(t-1)|)
                     (main.tex:274-278), applied to this benchmark.
    windowed_glr     Generalized likelihood ratio comparing local Poisson MLEs
                     in [t-W,t) vs [t,t+W) at every t -- can track a drifting
                     baseline the way a whole-series CUSUM cannot, since only
                     local history is used at each candidate point.
    bocpd            Bayesian online change-point detection (Adams & MacKay
                     2007), Gamma-Poisson conjugate, constant hazard. Point
                     estimate is argmax_t P(run length resets at t | data),
                     the standard online filtering estimate (no retrospective
                     smoothing correction, to keep this a genuine online
                     baseline).
    l2_segmentation  Exact l2 segmentation: ruptures.Dynp(model="l2"), the
                     exact least-squares single split, forced to exactly one
                     breakpoint via predict(n_bkps=1), or the same split in
                     O(n) from cumulative sums (solver="cumsum"). Not PELT --
                     see its docstring.
    kernel_cpd       ruptures.KernelCPD(kernel="rbf"), same forcing -- the
                     "recent non-parametric" method R1 Q5 asks for.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

__all__ = [
    "DetectionResult",
    "bin_events",
    "bocpd",
    "cusum_oracle",
    "cusum_practical",
    "kernel_cpd",
    "l2_segmentation",
    "run_all_baselines",
    "warm_up",
    "windowed_glr",
]


@dataclass
class DetectionResult:
    t_hat: float | None
    score: np.ndarray | None
    score_times: np.ndarray | None
    runtime: float
    method: str


def bin_events(times, delta: float, t_max: float | None = None):
    """Per-bin event counts on a uniform grid, independent of cpd.detect's
    cumulative convention (kept separate deliberately, so a bug in one binning
    path cannot silently propagate into the other).

    Returns (counts, left_edges): counts[i] = #events in [left_edges[i],
    left_edges[i]+delta).
    """
    times = np.sort(np.asarray(times, dtype=float))
    if t_max is None:
        t_max = float(times[-1]) if times.size else 0.0
    n = max(1, int(np.floor(t_max / delta)))
    edges = delta * np.arange(n + 1)
    counts, _ = np.histogram(times, bins=edges)
    return counts.astype(float), edges[:-1]


def _rolling_sum(counts: np.ndarray, window: int) -> np.ndarray:
    """out[t] = sum(counts[t-window:t]) for t >= window, else nan."""
    n = counts.size
    cum = np.concatenate([[0.0], np.cumsum(counts)])
    out = np.full(n, np.nan)
    if n > window:
        idx = np.arange(window, n)
        out[idx] = cum[idx] - cum[idx - window]
    return out


# ------------------------------------------------------------------ CUSUM ----

def cusum_oracle(
    counts: np.ndarray, delta: float, lambda0: float, lambda1: float
) -> DetectionResult:
    """Two-segment Poisson MLE changepoint given known (or best-constant
    time-averaged) pre/post rates lambda0, lambda1.

    ll(t) = S1(t) ln(lambda0) - delta*lambda0*t
          + S2(t) ln(lambda1) - delta*lambda1*(n-t)
    where S1(t) = sum(counts[:t]); t_hat = argmax_t ll(t).
    """
    t0 = time.perf_counter()
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    if n < 2 or lambda0 <= 0 or lambda1 <= 0:
        return DetectionResult(None, None, None, time.perf_counter() - t0, "cusum_oracle")

    cum = np.concatenate([[0.0], np.cumsum(counts)])
    total = cum[-1]
    idx = np.arange(1, n)
    s1 = cum[idx]
    s2 = total - s1
    ll = (
        s1 * np.log(lambda0) - delta * lambda0 * idx
        + s2 * np.log(lambda1) - delta * lambda1 * (n - idx)
    )
    best = int(idx[np.argmax(ll)])
    runtime = time.perf_counter() - t0
    return DetectionResult(best * delta, ll, idx * delta, runtime, "cusum_oracle")


def cusum_practical(
    counts: np.ndarray, delta: float, *, window: int = 20, k_sigma: float = 1.0
) -> DetectionResult:
    """One-sided CUSUM with a trailing-window baseline estimate (no oracle
    rates). S_t = max(0, S_{t-1} + (counts[t] - lambda0_hat(t) - k)), with
    k = k_sigma*sqrt(lambda0_hat(t)) and lambda0_hat(t) the mean of the
    preceding `window` bins. t_hat = argmax_t S_t (localization, not a
    first-crossing alarm -- see module docstring).
    """
    t0 = time.perf_counter()
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    if n <= window + 1:
        return DetectionResult(None, None, None, time.perf_counter() - t0, "cusum_practical")

    lambda0_hat = _rolling_sum(counts, window) / window
    S = np.zeros(n)
    for t in range(window, n):
        k = k_sigma * np.sqrt(max(lambda0_hat[t], 1e-9))
        S[t] = max(0.0, S[t - 1] + (counts[t] - lambda0_hat[t] - k))

    valid = S[window:]
    if not np.any(valid > 0):
        t_hat = None
    else:
        peak = window + int(np.argmax(valid))
        # Retrospective CUSUM localization is NOT argmax(S) -- S keeps
        # climbing for the whole `window` after a jump, since the trailing
        # baseline only fully reflects the new rate once it has slid past
        # the jump, so the peak marks where the climb ENDS, not where it
        # started (an early version of this function used argmax directly
        # and was biased low by up to a full window). The standard estimator
        # instead backtracks from the peak to the last reset (S=0), i.e. the
        # start of the final ascending run.
        zeros_before_peak = np.flatnonzero(S[: peak + 1] <= 0.0)
        reset_at = int(zeros_before_peak[-1]) + 1 if zeros_before_peak.size else window
        t_hat = reset_at * delta
    runtime = time.perf_counter() - t0
    return DetectionResult(t_hat, S, delta * np.arange(n), runtime, "cusum_practical")


# -------------------------------------------------------------------- GLR ----

def _xlogx_over_c(x: np.ndarray, c: float) -> np.ndarray:
    """x*log(x/c), safe at x=0 (limit is 0)."""
    out = np.zeros_like(x)
    m = x > 0
    out[m] = x[m] * np.log(x[m] / c)
    return out


def windowed_glr(counts: np.ndarray, delta: float, *, window: int = 20) -> DetectionResult:
    """Local Poisson GLR: at each t, compare [t-W,t) vs [t,t+W) via the
    two-segment vs one-segment Poisson log-likelihood ratio,

        G(t) = N_A ln(N_A/(W delta)) + N_B ln(N_B/(W delta))
               - N_tot ln(N_tot/(2W delta))

    t_hat = argmax_t G(t). Unlike cusum_oracle/cusum_practical (whole-series
    two-segment or single-trailing-baseline), this compares only LOCAL history
    on each side of t, so it can partially track a drifting baseline.
    """
    t0 = time.perf_counter()
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    W = window
    if n <= 2 * W:
        return DetectionResult(None, None, None, time.perf_counter() - t0, "windowed_glr")

    cum = np.concatenate([[0.0], np.cumsum(counts)])
    idx = np.arange(W, n - W)
    sum_a = cum[idx] - cum[idx - W]
    sum_b = cum[idx + W] - cum[idx]
    sum_t = sum_a + sum_b

    g = (
        _xlogx_over_c(sum_a, W * delta)
        + _xlogx_over_c(sum_b, W * delta)
        - _xlogx_over_c(sum_t, 2 * W * delta)
    )
    best = int(idx[np.argmax(g)])
    runtime = time.perf_counter() - t0
    return DetectionResult(best * delta, g, idx * delta, runtime, "windowed_glr")


# ------------------------------------------------------------------ BOCPD ----

def bocpd(
    counts: np.ndarray,
    delta: float,
    *,
    hazard_mean_time: float = 20.0,
    alpha0: float | None = None,
    beta0: float | None = None,
    prior_weight: float = 1.0,
    skip_first: int = 1,
) -> DetectionResult:
    """Bayesian online change-point detection (Adams & MacKay 2007),
    Gamma-Poisson conjugate model, constant hazard H = delta/hazard_mean_time
    (so `hazard_mean_time` is the prior mean time between changepoints).

    If `alpha0`/`beta0` are not given, the prior is scaled to match the
    series' own marginal mean count: beta0 = prior_weight, alpha0 =
    prior_weight * counts.mean() / delta. A fixed Gamma(1,1) (mean rate 1 --
    e.g. ~0.1 events/bin at delta=0.1) is not "weakly informative" once actual
    counts are in the tens or hundreds per bin: scored against real data at
    that scale, EVERY branch's predictive fit -- including a correct reset --
    is astronomically unlikely under it, and the reset hypothesis (starting
    from that same badly-scaled prior) ends up looking uniformly worse than
    an already-adapted branch even exactly at a genuine change, so cp_prob
    never discriminates. Matching the prior's scale to the data (standard
    practice for BOCPD in applications where the count scale is not O(1)) is
    what lets a reset compete once the old branch's fit collapses.

    t_hat = argmax_{t >= skip_first} P(r_t = 0 | x_{1:t}), the run-length
    posterior's changepoint mass at each t. `skip_first` bins are excluded
    from the argmax because the algorithm always starts "fresh" at t=0 with
    no history to compare against, which otherwise creates a spurious edge
    peak unrelated to the data.
    """
    t0 = time.perf_counter()
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    if n < 2:
        return DetectionResult(None, None, None, time.perf_counter() - t0, "bocpd")

    if beta0 is None:
        beta0 = prior_weight
    if alpha0 is None:
        mean_count = max(float(counts.mean()), 1e-6)
        alpha0 = prior_weight * mean_count / delta

    hazard = np.clip(delta / hazard_mean_time, 1e-6, 1 - 1e-6)
    log_h = np.log(hazard)
    log_1mh = np.log(1 - hazard)

    alphas = np.array([alpha0])
    betas = np.array([beta0])
    log_p = np.array([0.0])  # log P(r_0 = 0) trivially
    cp_prob = np.zeros(n)

    log_p_nb0 = np.log(beta0 / (beta0 + delta))
    log_p_nb0_comp = np.log(delta / (beta0 + delta))

    for t in range(n):
        x = counts[t]

        # growth: each live branch continues, weighted by ITS OWN (already
        # adapted) predictive fit to x_t.
        p_nb = betas / (betas + delta)
        log_pred = (
            gammaln(x + alphas) - gammaln(alphas) - gammaln(x + 1)
            + alphas * np.log(p_nb) + x * np.log(1 - p_nb)
        )
        log_growth = log_p + log_pred + log_1mh

        # reset: every branch contributes its PRIOR mass weighted by hazard,
        # but x_t is scored under the FRESH (alpha0, beta0) prior -- not under
        # any branch's adapted parameters. Using log_pred here (as a first
        # attempt did) lets a well-adapted branch's good fit leak into the
        # reset hypothesis's credit, which decouples cp_prob from how well a
        # reset actually explains the data; it becomes ~exp(log_h - log_1mh)
        # times the best branch regardless of fit, flat and non-informative.
        log_pred_reset = (
            gammaln(x + alpha0) - gammaln(alpha0) - gammaln(x + 1)
            + alpha0 * log_p_nb0 + x * log_p_nb0_comp
        )
        log_cp = logsumexp(log_p + log_h) + log_pred_reset

        new_log_p = np.concatenate([[log_cp], log_growth])
        new_log_p -= logsumexp(new_log_p)

        alphas = np.concatenate([[alpha0], alphas + x])
        betas = np.concatenate([[beta0], betas + delta])
        cp_prob[t] = np.exp(new_log_p[0])
        log_p = new_log_p

    search = cp_prob.copy()
    search[:skip_first] = -np.inf
    best = int(np.argmax(search))
    runtime = time.perf_counter() - t0
    return DetectionResult(best * delta, cp_prob, delta * np.arange(n), runtime, "bocpd")


# --------------------------------------------------------------- ruptures ----

def l2_segmentation(
    counts: np.ndarray, delta: float, *, min_size: int = 2, solver: str = "dynp"
) -> DetectionResult:
    """Exact l2 segmentation: the single split minimizing the within-segment
    sum of squares, via ruptures' exact solver `Dynp`. This is NOT PELT
    (earlier versions labeled it "pelt").

    `solver="cumsum"` finds the same split in O(n): each candidate's cost
    sum(x^2) - (sum x)^2/len comes from cumulative sums of the centred counts
    and their squares, where Dynp recomputes a variance per candidate, O(n^2)
    in total. Both scan splits k = min_size .. n - min_size and keep the first
    minimizer. The accuracy benchmarks use "dynp"; the runtime comparison
    (scripts/run_runtime_scaling.py) uses "cumsum", since timing Dynp would
    charge the method for ruptures' general-purpose solver rather than for the
    single split the method computes.

    NOTE: `ruptures.Pelt.predict()` only accepts a penalty (`pen`), not a
    fixed breakpoint count -- PELT's whole design is penalty-driven pruned
    search over an UNKNOWN number of breakpoints, so it cannot be asked for
    "exactly one" directly. Since we know a priori there is exactly one change
    point, the correct tool for that is ruptures' exact solver, `Dynp`
    (dynamic programming), which does accept `n_bkps` and finds the true
    global optimum under the same l2 cost PELT uses -- strictly better than
    approximating with a penalty threshold tuned to usually yield one
    breakpoint. No native score curve is exposed here; see windowed_glr /
    cusum_practical for methods with a diagnostic curve.
    """
    if solver not in ("dynp", "cumsum"):
        raise ValueError(f"solver must be 'dynp' or 'cumsum', got {solver!r}")
    t0 = time.perf_counter()

    counts = np.asarray(counts, dtype=float)
    n = counts.size
    if n <= 2 * min_size:
        return DetectionResult(None, None, None, time.perf_counter() - t0, "l2_segmentation")

    if solver == "cumsum":
        # centring leaves every segment's sum of squares unchanged and keeps
        # q - s^2/len from cancelling catastrophically at large counts
        x = counts - counts.mean()
        s = np.cumsum(x)
        q = np.cumsum(x * x)
        k = np.arange(min_size, n - min_size + 1)  # left segment is x[:k]
        left = q[k - 1] - s[k - 1] ** 2 / k
        right = (q[-1] - q[k - 1]) - (s[-1] - s[k - 1]) ** 2 / (n - k)
        t_hat = int(k[np.argmin(left + right)]) * delta
    else:
        import ruptures as rpt

        signal = counts.reshape(-1, 1)
        algo = rpt.Dynp(model="l2", min_size=min_size, jump=1).fit(signal)
        bkps = algo.predict(n_bkps=1)
        t_hat = bkps[0] * delta if bkps and bkps[0] < n else None
    runtime = time.perf_counter() - t0
    return DetectionResult(t_hat, None, None, runtime, "l2_segmentation")


def kernel_cpd(counts: np.ndarray, delta: float, *, kernel: str = "rbf", min_size: int = 2) -> DetectionResult:
    """ruptures.KernelCPD, forced to exactly one breakpoint."""
    t0 = time.perf_counter()
    import ruptures as rpt

    counts = np.asarray(counts, dtype=float)
    n = counts.size
    if n <= 2 * min_size:
        return DetectionResult(None, None, None, time.perf_counter() - t0, f"kernel_{kernel}")

    signal = counts.reshape(-1, 1)
    algo = rpt.KernelCPD(kernel=kernel, min_size=min_size).fit(signal)
    bkps = algo.predict(n_bkps=1)
    t_hat = bkps[0] * delta if bkps and bkps[0] < n else None
    runtime = time.perf_counter() - t0
    return DetectionResult(t_hat, None, None, runtime, f"kernel_{kernel}")


# ----------------------------------------------------------------- runner ----

def run_all_baselines(
    counts: np.ndarray,
    delta: float,
    *,
    lambda0: float | None = None,
    lambda1: float | None = None,
    cusum_window: int = 20,
    glr_window: int = 20,
    bocpd_hazard_time: float = 20.0,
    methods: tuple[str, ...] | None = None,
) -> dict[str, DetectionResult]:
    """Run the requested baselines on identical `counts`.

    `cusum_oracle` is skipped (not an error) if lambda0/lambda1 are not
    supplied, since it has no oracle information to use in that case.
    """
    available = {
        "cusum_oracle": lambda: (
            cusum_oracle(counts, delta, lambda0, lambda1)
            if lambda0 is not None and lambda1 is not None
            else None
        ),
        "cusum_practical": lambda: cusum_practical(counts, delta, window=cusum_window),
        "windowed_glr": lambda: windowed_glr(counts, delta, window=glr_window),
        "bocpd": lambda: bocpd(counts, delta, hazard_mean_time=bocpd_hazard_time),
        "l2_segmentation": lambda: l2_segmentation(counts, delta),
        "kernel_cpd": lambda: kernel_cpd(counts, delta, kernel="rbf"),
    }
    names = methods or tuple(available)
    out = {}
    for name in names:
        r = available[name]()
        if r is not None:
            out[name] = r
    return out


def warm_up() -> None:
    """Pay ruptures' one-time Python import cost before any timed call.

    `l2_segmentation`/`kernel_cpd` import ruptures lazily (inside the function
    body) so that modules never touching those two methods don't pay its
    import cost. The side effect: the FIRST l2_segmentation/kernel_cpd call in
    a fresh process absorbs that import (observed: ~0.7s, vs ~0.002s on every
    call after).
    Averaged over many trials this barely moves a mean, but for the COVID
    setting -- a single run per method, not averaged -- it would otherwise
    misreport whichever method happened to run first as dramatically slower.
    Call this once, before starting any timed run.
    """
    dummy = np.ones(10)
    l2_segmentation(dummy, 1.0)
    kernel_cpd(dummy, 1.0)
