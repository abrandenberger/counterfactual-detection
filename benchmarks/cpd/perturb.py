"""Observation-model operators (Task B.0, answering R1 Q6).

Everything the paper has done so far assumes that the map from infection
events to reported counts is the identity. These operators make it explicit,
so each departure from it is testable in isolation:

    process model  ->  OBSERVATION MODEL  ->  detector
    (simulate.py)      (this module)          (detect.py)

Every operator takes an event-time array and returns an event-time array --
including `bin_thin`, which uses bins only to decide *which* events share a
keep-probability. One type throughout means the operators compose freely and
binning stays the detector's business. The canonical order is physical:

    under_report -> reporting_delay -> day_of_week -> bin_thin
      (never          (pipeline         (weekday       (batch-level
       tested)         latency)          cadence)       reporting loss)

`observe()` applies them in that order.

TWO DESIGN POINTS worth knowing before reading the code.

1. Delay and day-of-week CONSERVE the event count; under-reporting and
   bin-thinning do not. The paper's framework is a functional of the
   *cumulative* count N(t), so an operator that models a timing artifact as a
   multiplicative factor on daily counts corrupts exactly the quantity being
   analysed. A case reported on Tuesday instead of Monday was not lost. Hence
   `day_of_week` defaults to `mode="reallocate"`; `mode="thin"` reproduces the
   usual multiplicative implementation only so its cost can be measured.

2. Reporting delay is parameterized by (mean, CV), not (shape, scale). A
   deterministic delay translates N(t) bodily: it biases t_hat by exactly the
   mean and leaves the estimator's dispersion untouched. Only the delay's
   spread blurs the signal. Parameterizing by (k, theta) confounds the two;
   (mean, CV) separates them, and CV is the axis that matters.

Every operator is the exact identity at zero strength, and returns without
drawing from `rng` in that case, so an unperturbed arm of a paired comparison
is bitwise identical to the cached original.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "DOW_SOUTH_DAKOTA",
    "bin_thin",
    "day_of_week",
    "dow_deferral_rates",
    "gamma_from_mean_cv",
    "observe",
    "reporting_delay",
    "under_report",
]


# ---------------------------------------------------------------- delay ----

def gamma_from_mean_cv(mean: float, cv: float) -> tuple[float, float]:
    """(shape k, scale theta) of the Gamma with the given mean and CV.

    k = 1/cv^2, theta = mean*cv^2. Exposed rather than inlined so the mapping
    is auditable from the sweep configs: cv=1 is the exponential (k=1), and
    the literature's fitted onset-to-report delays sit near cv=0.73
    (Lombardy: Gamma(shape 1.88, rate 0.26), mean 7.3 d).
    """
    if cv <= 0:
        raise ValueError(f"cv must be > 0 for a Gamma, got {cv}")
    return 1.0 / cv**2, mean * cv**2


def reporting_delay(
    times,
    mean: float,
    cv: float = 1.0,
    *,
    rng: np.random.Generator | None = None,
    dist: str = "gamma",
) -> np.ndarray:
    """t_i -> t_i + Delay, with Delay >= 0 i.i.d. of the given mean and CV.

    Parameters
    ----------
    mean : float
        Mean delay, in the same time units as `times`.
    cv : float
        Coefficient of variation. `cv=0` is a deterministic shift (a pure
        translation -- included so the sweep can show it costs nothing);
        `cv=1` is the exponential.
    dist : {"gamma", "lognormal"}
        `"lognormal"` is matched on (mean, CV) and is available because the
        Korean nationwide analysis found lognormal fit onset-to-report better
        than Gamma; at equal CV it has the heavier right tail.

    Returns sorted times.
    """
    times = np.asarray(times, dtype=float)
    if mean == 0:
        return times.copy()
    if mean < 0:
        raise ValueError(f"mean delay must be >= 0, got {mean}")
    if cv == 0:
        return times + mean

    rng = rng or np.random.default_rng()
    n = times.size
    if dist == "gamma":
        k, theta = gamma_from_mean_cv(mean, cv)
        delay = rng.gamma(k, theta, size=n)
    elif dist == "lognormal":
        # mean = exp(mu + s^2/2), cv^2 = exp(s^2) - 1
        s2 = np.log1p(cv**2)
        mu = np.log(mean) - s2 / 2.0
        delay = rng.lognormal(mu, np.sqrt(s2), size=n)
    else:
        raise ValueError(f"dist must be 'gamma' or 'lognormal', got {dist!r}")
    return np.sort(times + delay)


# -------------------------------------------------------- under-reporting ----

def under_report(times, q: float, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Keep each event independently with probability `q`.

    Constant `q` scales the signal by `q` and the Poisson noise by `sqrt(q)`,
    so the SNR falls only as `sqrt(q)` -- i.e. this should reproduce the
    existing A/sqrt(B) sweeps with A/sqrt(B) -> sqrt(q)*A/sqrt(B), adding no
    new axis. That is the prediction the sweep tests.
    """
    times = np.asarray(times, dtype=float)
    if q == 1.0:
        return times.copy()
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if q == 0.0:
        return np.empty(0)
    rng = rng or np.random.default_rng()
    return times[rng.random(times.size) < q]


# --------------------------------------------------- correlated bin loss ----

def bin_thin(
    times,
    delta: float,
    q_bar: float,
    rho: float,
    *,
    rng: np.random.Generator | None = None,
    t_max: float | None = None,
) -> np.ndarray:
    """Thin with a keep-probability that is random per bin and shared within it.

    `q_t ~ Beta` with `E[q_t] = q_bar` and `Var(q_t) = rho*q_bar*(1-q_bar)`;
    each event in bin `t` is then kept independently w.p. `q_t`, so
    `kept_t | q_t ~ Binomial(count_t, q_t)`.

    The single knob `rho` (the Beta intraclass correlation) interpolates
    between the two operators the revision plan listed separately:

        rho = 0  ->  q_t == q_bar, i.e. exactly i.i.d. `under_report`
        rho = 1  ->  q_t in {0,1} w.p. q_bar, i.e. dropping whole bins

    so this family *contains* both, and `rho` is the axis that separates them.
    Why it is not redundant with `under_report`: i.i.d. thinning leaves the
    variance proportional to lambda, but per-bin randomness adds a
    `Var(q)*lambda^2` term, which grows faster than the signal. So `rho`, not
    `q_bar`, is what eventually breaks detection.

    `delta` is the reporting-batch width, which need not equal the detector's
    binning width -- keeping them separate is the point, since a mismatch
    between the two is what aliases.
    """
    times = np.asarray(times, dtype=float)
    if q_bar == 1.0 and rho == 0.0:
        return times.copy()
    if not 0.0 <= q_bar <= 1.0:
        raise ValueError(f"q_bar must be in [0, 1], got {q_bar}")
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    if rho == 0.0:
        return under_report(times, q_bar, rng=rng)
    if times.size == 0:
        return times.copy()

    rng = rng or np.random.default_rng()
    if delta <= 0:
        raise ValueError(f"delta must be > 0, got {delta}")

    t0 = 0.0 if t_max is None else 0.0
    idx = np.floor((times - t0) / delta).astype(np.int64)
    idx -= idx.min()
    n_bins = int(idx.max()) + 1

    if rho == 1.0:
        # degenerate Beta: q_t is Bernoulli(q_bar) -- keep or drop whole bins
        q = (rng.random(n_bins) < q_bar).astype(float)
    else:
        # Beta(a, b) with mean m and Var = m(1-m)/(a+b+1) => a+b = 1/rho - 1
        nu = 1.0 / rho - 1.0
        q = rng.beta(q_bar * nu, (1.0 - q_bar) * nu, size=n_bins)

    return times[rng.random(times.size) < q[idx]]


# ------------------------------------------------------------ day of week ----

# Relative reporting intensity by weekday (Monday = index 0), measured from
# the paper's own dataset: NYT us-counties.csv, South Dakota statewide,
# 2020-07-01..2020-09-30 -- the exact series behind sd_d2_v2/sd_d5_v2.
# Computed as the mean ratio of daily counts to a *centred* 7-day mean (a
# trailing window is itself weekday-dependent and would bias the estimate);
# see scripts/measure_dow_profile.py. Stored unnormalized; every consumer
# normalizes to mean 1.
#
# The swing is +-29% (max/min = 1.88) and weekday alone explains 36% of the
# variance of the detrended series -- about twice the US national swing
# (max/min = 1.38). The dip is Mon/Tue rather than Sat/Sun, consistent with
# weekend specimen collection surfacing two days later.
#
# Stability: re-measured over Jun-Dec 2020 the shape is unchanged (same rank
# order, max/min 1.94, 38% of variance) but individual weekdays move by up to
# 0.11 -- Wednesday is 1.046 in the paper's window and 1.158 over the wider
# one. So treat this as a profile good to ~0.1 per weekday, not to 3 decimals,
# and let `strength` carry the uncertainty: the sweep spans 0 to 2x precisely
# because the measured point is not sharp.
DOW_SOUTH_DAKOTA = np.array([0.655, 0.736, 1.046, 1.143, 1.157, 1.233, 0.990])

# US national over the same window, for contrast.
DOW_US_NATIONAL = np.array([0.907, 0.960, 1.003, 1.078, 1.179, 1.017, 0.856])


def _dow_profile(profile, strength: float) -> np.ndarray:
    """Normalize a weekday profile to mean 1 and scale it in log space.

    `strength=0` gives the uniform profile (the operator switched off),
    `strength=1` the profile as given, `strength=2` twice the effect in logs.
    """
    p = np.asarray(profile, dtype=float)
    if p.shape != (7,):
        raise ValueError(f"profile must have 7 entries, got {p.shape}")
    if np.any(p <= 0):
        raise ValueError("profile entries must be positive")
    p = p / p.mean()
    p = p**strength
    return p / p.mean()


def dow_deferral_rates(profile) -> np.ndarray:
    """Per-weekday forward-deferral probabilities realizing `profile` exactly.

    Solves the reallocation exactly rather than approximating it. With unit
    natural intensity on every day, let `g_d` be the mass carried into day `d`
    from the day before and `f_d` the fraction of the mass present on day `d`
    that is pushed to day `d+1`. Then

        observed_d = (1 - f_d)(1 + g_d) = p_d,   g_{d+1} = f_d (1 + g_d)

    so `g_{d+1} = 1 + g_d - p_d`, a cumulative sum around the 7-cycle,
    determined up to a constant (`sum p_d = 7` makes it consistent). Choosing
    the constant so `min g_d = 0` gives the minimal-deferral solution, and
    `f_d = g_{d+1} / (1 + g_d)`, automatically in [0, 1).

    Multi-day deferrals arise on their own: mass pushed to `d+1` is subject to
    `f_{d+1}` in turn, so a case can slip several days when consecutive days
    are both under-reporting.
    """
    p = np.asarray(profile, dtype=float)
    g = np.empty(7)
    g[0] = 0.0
    for d in range(6):
        g[d + 1] = 1.0 + g[d] - p[d]
    g = g - g.min()
    g_next = np.roll(g, -1)
    return g_next / (1.0 + g)


def day_of_week(
    times,
    *,
    profile=DOW_SOUTH_DAKOTA,
    strength: float = 1.0,
    day_length: float = 1.0,
    origin: float = 0.0,
    mode: str = "reallocate",
    deterministic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Impose a weekly reporting cadence on event times.

    Parameters
    ----------
    profile : (7,) array
        Relative reporting intensity, Monday first. Defaults to the profile
        measured from the paper's own South Dakota series.
    strength : float
        0 switches the operator off exactly; 1 is the measured effect.
    day_length : float
        Length of one day in the units of `times`. The simulations run in
        arbitrary time units, so this is what sets the artifact's period
        (7*day_length) relative to the epidemic's own timescale.
    mode : {"reallocate", "thin"}
        "reallocate" defers events forward in time, conserving the total --
        the mechanism that actually operates in surveillance data, and the
        only one consistent with analysing the cumulative count N(t).
        "thin" drops events with weekday-dependent probability, reproducing
        the usual multiplicative implementation; kept for comparison only.
    deterministic : bool
        Reallocation only. `False` defers each event independently w.p. f_d,
        so the deferred *count* is Binomial -- the realistic model, since
        whether any one case clears the pipeline today is not coordinated with
        any other. `True` defers exactly `round(f_d * n)` events (the latest
        in the day, i.e. a batch cut-off), giving the same weekly profile with
        no count noise at all.

        The pair separates the operator's two effects: a purely PERIODIC
        artifact, which any 7-day window removes exactly, and extra
        DISPERSION from individual-level randomness, which no window removes.
        Only the stochastic version has the second, so comparing them
        attributes any residue that survives a 7-day window.

    Returns sorted times.
    """
    times = np.asarray(times, dtype=float)
    if strength == 0 or times.size == 0:
        return times.copy()
    p = _dow_profile(profile, strength)
    rng = rng or np.random.default_rng()

    if mode == "thin":
        weekday = (np.floor((times - origin) / day_length).astype(np.int64)) % 7
        keep = p[weekday] / p.max()
        return times[rng.random(times.size) < keep]

    if mode != "reallocate":
        raise ValueError(f"mode must be 'reallocate' or 'thin', got {mode!r}")

    f = dow_deferral_rates(p)

    # Sweep calendar days forward. Deferred mass joins the next day's pool and
    # is subject to that day's rate in turn, which is what the derivation of
    # `dow_deferral_rates` assumes.
    day = np.floor((times - origin) / day_length).astype(np.int64)
    frac = times - (origin + day * day_length)   # preserved within-day offset
    out_day = day.copy()

    order = np.argsort(day, kind="stable")
    pending: list[int] = []          # event indices carried into the current day
    pos = 0
    d = int(day.min())
    last = int(day.max())
    while d <= last or pending:
        while pos < order.size and day[order[pos]] == d:
            pending.append(int(order[pos]))
            pos += 1
        if pending:
            arr = np.fromiter(pending, dtype=np.int64, count=len(pending))
            if deterministic:
                # exactly round(f*n) events, the latest of the day (batch cut-off)
                k = int(round(f[d % 7] * arr.size))
                arr = arr[np.argsort(times[arr], kind="stable")]
                deferred = np.zeros(arr.size, dtype=bool)
                if k:
                    deferred[-k:] = True
            else:
                deferred = rng.random(arr.size) < f[d % 7]
            out_day[arr] = d
            out_day[arr[deferred]] = d + 1
            pending = arr[deferred].tolist()
        d += 1
        if d > last and not pending:
            break

    return np.sort(origin + out_day * day_length + frac)


# ------------------------------------------------------------ composition ----

def observe(
    times,
    *,
    q: float = 1.0,
    delay_mean: float = 0.0,
    delay_cv: float = 1.0,
    delay_dist: str = "gamma",
    dow_strength: float = 0.0,
    dow_profile=DOW_SOUTH_DAKOTA,
    dow_mode: str = "reallocate",
    day_length: float = 1.0,
    bin_delta: float | None = None,
    bin_q_bar: float = 1.0,
    bin_rho: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply the full observation model in the canonical (physical) order.

    Defaults are the identity, and each operator short-circuits at zero
    strength without drawing, so `observe(times)` is bitwise `times` and a
    partially-perturbed call consumes rng only for the operators in play.
    """
    rng = rng or np.random.default_rng()
    out = under_report(times, q, rng=rng)
    out = reporting_delay(out, delay_mean, delay_cv, rng=rng, dist=delay_dist)
    out = day_of_week(
        out, profile=dow_profile, strength=dow_strength,
        day_length=day_length, mode=dow_mode, rng=rng,
    )
    if bin_delta is not None:
        out = bin_thin(out, bin_delta, bin_q_bar, bin_rho, rng=rng)
    return out
