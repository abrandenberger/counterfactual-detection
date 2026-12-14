"""Paired comparison harness: our detector + all baselines run on IDENTICAL
per-trial series, so error and runtime comparisons are apples-to-apples
within a trial (Task A: R1 Q5, R1 Q10, R2 Q5).

Scope note: this delivers localization accuracy (mean |t_hat - t*| with
dispersion) and runtime, across settings 1 (flat baseline), 2 (non-stationary
baseline), 3 (tree + high-degree vertex), and 5 (COVID). Clique injection
(setting 4) is skipped for this pass, at the user's direction -- it was added
mainly as a proof-of-concept that the method generalizes past a single
super-spreader, and no referee comment specifically targets it.

False-alarm rate is deferred, not silently dropped: the six methods' native
statistics (CUSUM's S_t, GLR's G(t), BOCPD's posterior probability, the
l2-segmentation/kernel discrete forced breakpoint) are not on comparable
scales, and a fair cross-method threshold calibration is a substantial
sub-project of its own --
see the open questions in TASK_A_FINDINGS.md.

HYPERPARAMETER POLICY -- and two dead ends worth recording, because they
change what "setting 2" means and how this harness is built.

  1. First attempt used a fixed ell=3 for us and window=20 bins for
     cusum_practical/windowed_glr. Against a sine-modulated baseline this made
     "ours" look worse than cusum_oracle/l2_segmentation -- but tracing the derivative
     curve showed the peak was landing at t=2*pi, the sine's own steepest
     point, not the injected jump. That's not a bug: at A/B < 1 this is
     exactly main.tex:170's "sqrt(B) << A << B" hard regime.

  2. A periodic (sine) non-stationary baseline turned out to be a poor test
     of "non-stationarity" specifically: a long window nearly averages a
     periodic signal to zero (so windowed_glr got BETTER as frequency rose),
     while a k-th finite difference of sin(freq*t) scales as freq^k (so
     "ours" got WORSE as frequency rose) -- both artifacts of periodicity,
     not of genuine non-stationarity. Setting 2 was changed to a monotonic
     quadratic trend x(t) = 1 + c*(t/T)^2, matching main.tex Section 2.2's
     own "the trend is decreasing... the mean shift no longer tells the full
     story" illustrative example -- curving, not periodic, so no window
     choice can average it away, and its derivatives are bounded (finite
     polynomial degree), respecting the theory's own assumptions.

  3. Even a MILD quadratic trend (baseline growing 1.5x over the window) then
     made "ours" look far worse than every baseline, while a noiseless
     deterministic check of the identical series showed every ell from 2..8
     landing exactly on the true change point. The gap was real Poisson noise
     -- but the harness was sweeping ell for us while holding delta fixed at
     0.1, whereas cusum_practical/windowed_glr's window-in-bins grid, at that
     same fixed delta, already explores a range of smoothing TIMESCALES.
     Re-binning the SAME noisy trial at delta=0.4 (vs 0.1) recovered an exact
     answer at ell=2. main.tex Section 2.2 is explicit that delta is a
     bias-variance knob, same as a CUSUM/GLR window -- fixing it small for us
     while letting baselines pick their timescale freely was not a fair
     fight. Every method (ours AND baselines) now shares one DELTA_GRID, so
     everyone gets to choose their own smoothing timescale from the same set.

Every tunable method is evaluated over its grid (delta shared by all; ell for
ours; window-in-bins for cusum_practical/windowed_glr) and the BEST result per
trial is kept for the ACCURACY metric -- a standard benchmarking convention
that separates "what is this method's ceiling" from "how do you pick its
hyperparameter" (the latter is Task F's separate question). RUNTIME is
reported from the single winning configuration's own call, not the summed
cost of the grid search, so it still reflects real per-call deployment cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from cpd.baselines import (
    DetectionResult,
    bin_events,
    bocpd,
    cusum_oracle,
    cusum_practical,
    kernel_cpd,
    l2_segmentation,
    windowed_glr,
)
from cpd.detect import discrete_derivative

__all__ = [
    "DEFAULT_CUSUM_WINDOW_GRID",
    "DEFAULT_DELTA_GRID",
    "DEFAULT_ELL_GRID",
    "DEFAULT_GLR_WINDOW_GRID",
    "MethodStats",
    "OUR_METHOD_NAME",
    "SECOND_PARAM",
    "TrialOutcome",
    "aggregate",
    "run_one_trial",
]

OUR_METHOD_NAME = "derivative"

DEFAULT_ELL_GRID = (2, 3, 4, 5, 6, 7, 8)
DEFAULT_DELTA_GRID = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
DEFAULT_CUSUM_WINDOW_GRID = (10, 20, 40, 80)
DEFAULT_GLR_WINDOW_GRID = (10, 20, 40, 80)
# each method's tuned hyperparameter besides the shared delta (the others tune
# delta only), as the run scripts name it when saving per-trial winners
SECOND_PARAM = {OUR_METHOD_NAME: "ell", "cusum_practical": "window", "windowed_glr": "window"}


@dataclass
class TrialOutcome:
    method: str
    t_hat: float | None
    error: float
    runtime: float
    param: object = None  # winning (delta, ell-or-window), for auditing


def _score(t_hat: float | None, t_star: float, T: float) -> float:
    """error = T for a non-detection: the error of the worst possible guess
    in [0, T], so a non-detection is neither favored nor arbitrarily punished
    relative to a bad-but-present detection."""
    return abs(t_hat - t_star) if t_hat is not None else T


class _BestTracker:
    """Accumulates the best (lowest-error) DetectionResult seen so far for
    one method, across every (delta, method_param) combination tried."""

    def __init__(self, name: str, t_star: float, T: float):
        self.name = name
        self.t_star = t_star
        self.T = T
        self.best_err = np.inf
        self.best: TrialOutcome | None = None

    def offer(self, r: DetectionResult, param) -> None:
        err = _score(r.t_hat, self.t_star, self.T)
        if err < self.best_err:
            self.best_err = err
            self.best = TrialOutcome(self.name, r.t_hat, err, r.runtime, param)

    def result(self) -> TrialOutcome:
        assert self.best is not None, f"{self.name}: no candidates were offered"
        return self.best


def run_one_trial(
    times: np.ndarray,
    t_star: float,
    T: float,
    *,
    delta_grid: tuple = DEFAULT_DELTA_GRID,
    ell_grid: tuple = DEFAULT_ELL_GRID,
    lambda0: float | None = None,
    lambda1: float | None = None,
    cusum_window_grid: tuple = DEFAULT_CUSUM_WINDOW_GRID,
    glr_window_grid: tuple = DEFAULT_GLR_WINDOW_GRID,
    bocpd_hazard_time: float | None = None,
    methods: tuple[str, ...] | None = None,
) -> dict[str, TrialOutcome]:
    """Run our detector plus the requested baselines on one event-time series.

    Every method shares `delta_grid` (the binning resolution) and additionally
    sweeps its own hyperparameter (ell for ours; window-in-bins for
    cusum_practical/windowed_glr); the best result per method, over the full
    joint grid, is kept -- see the hyperparameter policy note in the module
    docstring for why delta must be shared rather than fixed for us alone.
    `methods` restricts which BASELINES run (ours always runs); values:
    cusum_oracle, cusum_practical, windowed_glr, bocpd, l2_segmentation,
    kernel_cpd.
    """
    want = set(methods) if methods is not None else {
        "cusum_oracle", "cusum_practical", "windowed_glr", "bocpd", "l2_segmentation",
        "kernel_cpd",
    }
    hazard_time = bocpd_hazard_time if bocpd_hazard_time is not None else T

    trackers = {OUR_METHOD_NAME: _BestTracker(OUR_METHOD_NAME, t_star, T)}
    for name in want:
        trackers[name] = _BestTracker(name, t_star, T)

    for delta in delta_grid:
        # ours: sweep ell at this delta
        for ell in ell_grid:
            t0 = time.perf_counter()
            vals, ts = _derivative_from_times(times, delta, ell, T)
            rt = time.perf_counter() - t0
            t_hat = None if vals.size == 0 else float(ts[int(np.argmax(np.abs(vals)))])
            trackers[OUR_METHOD_NAME].offer(
                DetectionResult(t_hat, None, None, rt, OUR_METHOD_NAME), (delta, ell)
            )

        counts, _ = bin_events(times, delta, t_max=T)

        if "cusum_oracle" in want and lambda0 is not None and lambda1 is not None:
            r = cusum_oracle(counts, delta, lambda0, lambda1)
            trackers["cusum_oracle"].offer(r, (delta, None))
        if "cusum_practical" in want:
            for w in cusum_window_grid:
                r = cusum_practical(counts, delta, window=w)
                trackers["cusum_practical"].offer(r, (delta, w))
        if "windowed_glr" in want:
            for w in glr_window_grid:
                r = windowed_glr(counts, delta, window=w)
                trackers["windowed_glr"].offer(r, (delta, w))
        if "bocpd" in want:
            r = bocpd(counts, delta, hazard_mean_time=hazard_time)
            trackers["bocpd"].offer(r, (delta, None))
        if "l2_segmentation" in want:
            r = l2_segmentation(counts, delta)
            trackers["l2_segmentation"].offer(r, (delta, None))
        if "kernel_cpd" in want:
            r = kernel_cpd(counts, delta)
            trackers["kernel_cpd"].offer(r, (delta, None))

    return {name: tr.result() for name, tr in trackers.items()}


def _derivative_from_times(times, delta, ell, T):
    from cpd.detect import binned_counts

    counts, _ = binned_counts(times, delta, t_max=T)
    return discrete_derivative(counts, delta, ell, align="center")


@dataclass
class MethodStats:
    errors: np.ndarray
    runtimes: np.ndarray
    params: list = None

    @property
    def mean(self) -> float:
        return float(np.mean(self.errors)) if self.errors.size else np.nan

    @property
    def median(self) -> float:
        return float(np.median(self.errors)) if self.errors.size else np.nan

    @property
    def std(self) -> float:
        return float(np.std(self.errors, ddof=1)) if self.errors.size > 1 else np.nan

    @property
    def sem(self) -> float:
        n = self.errors.size
        return self.std / np.sqrt(n) if n > 1 else np.nan

    @property
    def iqr(self) -> tuple[float, float]:
        if not self.errors.size:
            return (np.nan, np.nan)
        return (float(np.percentile(self.errors, 25)), float(np.percentile(self.errors, 75)))

    @property
    def mean_runtime(self) -> float:
        return float(np.mean(self.runtimes)) if self.runtimes.size else np.nan

    @property
    def median_runtime(self) -> float:
        return float(np.median(self.runtimes)) if self.runtimes.size else np.nan

    def __len__(self) -> int:
        return int(self.errors.size)


def aggregate(trial_outcomes: list[dict[str, TrialOutcome]]) -> dict[str, MethodStats]:
    """Per-method statistics over a list of run_one_trial(...) outputs.

    Methods absent from some trials (e.g. cusum_oracle skipped when no rates
    are given) are aggregated only over the trials where they ran.
    """
    all_methods: set[str] = set()
    for to in trial_outcomes:
        all_methods |= set(to)

    out = {}
    for m in sorted(all_methods):
        errs = np.array([to[m].error for to in trial_outcomes if m in to])
        rts = np.array([to[m].runtime for to in trial_outcomes if m in to])
        params = [to[m].param for to in trial_outcomes if m in to]
        out[m] = MethodStats(errs, rts, params)
    return out
