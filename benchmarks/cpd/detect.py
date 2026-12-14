"""Discrete-derivative change-point detection.

One implementation of the operator that the paper's Section 2.2 defines, replacing
the six copy-pasted variants across the notebooks (three of which used mutually
incompatible conventions).

The operator, per main.tex:232 and :243, is

    Delta_delta^(ell) N(t) = sum_j (-1)^(ell-j) C(ell,j) N(t + (j - ell + 1) delta)

whose stencil spans [t - (ell-1) delta, t + delta].

Two conventions differ from the legacy notebook code and are opt-in:

`align`
    The legacy code labels the value spanning bins[t-ell+1 .. t+1] with time
    t*delta, which sits (ell-2)*delta/2 away from the stencil centre. That drift
    is ell-dependent, so it biases any comparison across ell -- including the
    (ell, delta) error heatmaps, where at delta=1.0 it is the same size as the
    errors being plotted. `align="center"` labels each value with its stencil
    centre; `align="legacy"` reproduces the notebook labelling exactly.

`normalize`
    main.tex:243 defines the detection statistic with a 1/delta factor, which no
    notebook applies. Without it, heatmap cells at different delta compare
    quantities of different scale.
"""

from __future__ import annotations

import numpy as np
from scipy.special import comb

__all__ = [
    "binned_counts",
    "discrete_derivative",
    "derivative_from_times",
    "derivative_legacy_loop",
    "stencil_kernel",
]


def stencil_kernel(ell: int) -> np.ndarray:
    """Coefficients [(-1)^(ell-p) C(ell,p)]_{p=0..ell} of the ell-th difference."""
    p = np.arange(ell + 1)
    return np.where((ell - p) % 2 == 0, 1.0, -1.0) * comb(ell, p)


def binned_counts(times, delta: float, t_max: float | None = None):
    """Cumulative count N(t) on a uniform grid of width `delta`.

    Uses the `searchsorted` convention from sim_dense_subgraph.ipynb cell 2:
    ``counts[i] = #{events <= i*delta}``. The tree_simulations.ipynb variant
    labels bin i with time i*delta while counting through (i+1)*delta -- a full
    delta of offset -- and is deliberately not reproduced here.

    Returns
    -------
    counts : (n,) float array
    grid : (n,) float array of the corresponding times i*delta
    """
    times = np.asarray(times, dtype=float)
    times = np.sort(times)
    if t_max is None:
        t_max = float(times[-1]) if times.size else 0.0
    n = int(np.floor(t_max / delta)) + 1
    grid = delta * np.arange(n)
    counts = np.searchsorted(times, grid, side="right").astype(float)
    return counts, grid


def discrete_derivative(
    counts,
    delta: float,
    ell: int,
    *,
    stride: int = 1,
    align: str = "center",
    normalize: bool = False,
):
    """ell-th discrete derivative of a binned cumulative-count array.

    Parameters
    ----------
    counts : array
        Cumulative counts on a uniform grid of spacing `delta`.
    delta : float
        Grid spacing, in time units. Used for timestamps and normalization.
    ell : int
        Derivative order.
    stride : int
        Stencil step in *grid indices*. `stride=1` is the simulation convention.
        The COVID notebooks pass an integer day-stride here; in that case
        `delta` is the grid spacing (1 day) and the effective window is
        `stride*delta`.
    align : {"center", "legacy"}
        Timestamp convention (see module docstring).
    normalize : bool
        Divide by `delta` per main.tex:243.

    Returns
    -------
    values : (m,) array
    timestamps : (m,) array

    Notes
    -----
    Computed as `ell+1` vectorized slice additions rather than the doubly
    nested Python loop of the notebooks. That loop was evaluated 140 times per
    trial inside the heatmap sweeps and dominated their cost.
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.size
    span = ell * stride
    if n <= span:
        return np.empty(0), np.empty(0)

    w = stencil_kernel(ell)
    m = n - span
    values = np.zeros(m)
    for p in range(ell + 1):
        values += w[p] * counts[p * stride : p * stride + m]

    j = np.arange(m)
    if align == "center":
        # stencil spans indices [j, j+span]; centre is j + span/2
        timestamps = (j + span / 2.0) * delta
    elif align == "legacy":
        # notebook labels the value spanning [j, j+span] with (j + span - stride)
        timestamps = (j + span - stride) * delta
    else:
        raise ValueError(f"align must be 'center' or 'legacy', got {align!r}")

    if normalize:
        values = values / delta

    return values, timestamps


def derivative_from_times(
    times,
    delta: float,
    ell: int,
    *,
    align: str = "center",
    normalize: bool = False,
    t_max: float | None = None,
):
    """Bin event times, then take the ell-th discrete derivative."""
    counts, _ = binned_counts(times, delta, t_max=t_max)
    return discrete_derivative(
        counts, delta, ell, align=align, normalize=normalize
    )


def derivative_legacy_loop(counts, delta: float, ell: int, stride: int = 1):
    """Verbatim port of the notebook loop, for cross-checking only.

    Reproduces covid_analysis_v2/covid_analysis_meade.ipynb cell 3 including its
    off-by-one start index `(k-1)*delta - 1`, which reads `a[-1]` on the first
    iteration and wraps to the end of the array. Callers there mask it by
    truncating, but the defect is real; `discrete_derivative` does not have it.

    Returns the full-length zero-padded list the notebooks return.
    """
    a = list(np.asarray(counts, dtype=float))
    n = len(a)
    out = [0.0] * n
    for t in range((ell - 1) * stride - 1, n - stride):
        val = 0.0
        for j in range(ell + 1):
            new_val = comb(ell, j) * a[t + (j - ell + 1) * stride]
            val += (1.0 if (ell - j) % 2 == 0 else -1.0) * new_val
        out[t] = val
    return out
