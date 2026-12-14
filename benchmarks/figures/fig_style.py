"""Shared method registry for the Task A figures.

One place defining how each method is drawn, so colour/marker/label stay
identical across every panel -- a reader who learns "red circles = ours" in
the tree figure should not have to relearn it in the runtime figure.

Palette policy (see paper_style.py): the six BASELINES are 3+ unordered
categories, so they take Paul Tol's colourblind-safe `QUALITATIVE` scheme.
Our own method deliberately sits outside that scheme, in the house red with
a heavier line and larger marker: it is the subject of the comparison, not
one more interchangeable category, and every figure here is read as
"ours vs the reference class". Marker shapes are redundant with colour so
the figures survive greyscale printing (7 series is past the point where
colour alone is safe).
"""

from paper_style import COLORS, QUALITATIVE

# Draw order / legend order: ours first, then baselines grouped by family
# (CUSUM, GLR, Bayesian, ruptures).
METHOD_ORDER = [
    "derivative",
    "cusum_oracle",
    "cusum_practical",
    "windowed_glr",
    "bocpd",
    "l2_segmentation",
    "kernel_cpd",
]

METHODS = {
    "derivative": dict(
        label=r"Discrete derivative (ours)", short="ours",
        color=COLORS["red"], marker="o", lw=2.0, ms=5.0, zorder=6,
    ),
    "cusum_oracle": dict(
        label=r"CUSUM, oracle rates", short="CUSUM-or",
        color=QUALITATIVE[0], marker="v", lw=1.4, ms=4.5, zorder=4,   # indigo
    ),
    "cusum_practical": dict(
        label=r"CUSUM, trailing window", short="CUSUM",
        color=QUALITATIVE[2], marker="s", lw=1.4, ms=4.0, zorder=4,   # teal
    ),
    "windowed_glr": dict(
        label=r"Windowed GLR", short="GLR",
        color=QUALITATIVE[3], marker="^", lw=1.4, ms=4.5, zorder=4,   # green
    ),
    "bocpd": dict(
        label=r"BOCPD", short="BOCPD",
        color=QUALITATIVE[8], marker="D", lw=1.4, ms=3.8, zorder=4,   # purple
    ),
    "l2_segmentation": dict(
        label=r"$\ell_2$ segmentation", short=r"$\ell_2$ seg.",
        color=QUALITATIVE[4], marker="P", lw=1.4, ms=4.8, zorder=4,   # olive
    ),
    "kernel_cpd": dict(
        label=r"Kernel CPD", short="Kernel",
        color=QUALITATIVE[1], marker="X", lw=1.4, ms=4.8, zorder=4,   # light blue
    ),
}


def style_of(name):
    """Plot kwargs for a method: color/marker/linewidth/markersize/zorder."""
    m = METHODS[name]
    return dict(color=m["color"], marker=m["marker"], linewidth=m["lw"],
                markersize=m["ms"], zorder=m["zorder"])


def label_of(name, short=False):
    return METHODS[name]["short"] if short else METHODS[name]["label"]


def random_guess_error(t_star, t_max):
    """Expected |U - t*| for a uniform random guess U ~ Unif(0, t_max).

        E|U - t*| = (t*^2 + (t_max - t*)^2) / (2 t_max)

    Used as the "no information" reference in the tree figure: a method
    scoring WORSE than this is not merely imprecise, it is being actively
    pulled away from the change point (which is exactly what happens to the
    global two-segment CUSUM on a rate that is not globally two-piece
    constant). Computed from each trial's own realised (t*, t_max) rather
    than assumed.
    """
    return (t_star ** 2 + (t_max - t_star) ** 2) / (2.0 * t_max)
