"""
House style for publication-quality figures (matplotlib).

Usage:
    from paper_style import set_style, figsize, COLORS, savefig
    set_style()                       # closed box (default) -- see below
    set_style(spines="open")          # left+bottom only, if that fits better
    fig, ax = plt.subplots(figsize=figsize())
    ...
    savefig(fig, "degree_distribution")   # writes .pdf (vector, for LaTeX) + .png (preview)

Design choices (why, not just what) -- calibrated against reference figures
the user supplied (gravitational-wave / compact-object physics style) plus
Rougier, Droettboom & Bourne, "Ten Simple Rules for Better Figures" (PLOS
Comp Bio, 2014):
- Serif math-mode fonts (mathtext 'cm') so labels visually match a LaTeX article
  without requiring a system LaTeX install (fast, portable, no usetex fragility).
  If the user confirms LaTeX is installed and wants exact glyph matching, flip
  USE_REAL_LATEX = True below.
- BOTH spine styles are supported -- box (closed, ticks all 4 sides, matches
  the user's reference figures) and open (left+bottom only, classic minimal
  look). Neither is a silent default in practice: ask the user which fits a
  given figure, or match whatever they chose earlier in the same session for
  consistency across the paper. `set_style()` defaults to "box" only because
  that's what all 4 reference figures used, not because open is wrong.
- No gridlines by default. All 4 reference figures have none. Turn them on
  per-figure (ax.grid(True, alpha=0.25)) only when precise value-reading
  genuinely needs them (e.g. a dense log-log plot) -- ask the user if unsure.
- Two-tier colorblind-safe palette instead of one fixed cycle: CORE (a 2-color
  duo, pixel-sampled from the user's own reference figures) for simple A-vs-B
  comparisons, QUALITATIVE (Paul Tol's "muted" scheme) when 3+ *unordered*
  categories are needed. For *ordered* categories (a parameter sweep), sample
  discrete colors from SEQUENTIAL_CMAP instead of using a qualitative list --
  this is what the user's own reference figure does for its swept parameter.
- No figure titles: papers put the caption in LaTeX via \\caption{}; a baked-in
  title is redundant and often duplicates the caption text.
- Vector PDF as primary output -- LaTeX figures should never be rasterized
  unless there are thousands of scatter points (see savefig() note).
- Direct labeling (label_line()) as the preferred alternative to a legend
  when there are only 1-2 series -- lower cognitive load than a legend box,
  and matches the annotation style in the user's reference figures.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

# Flip to True only if you've confirmed a working LaTeX install in the
# rendering environment (slower, but exact glyph match with the paper).
USE_REAL_LATEX = False

# --- CORE: 2-color duo for simple A-vs-B comparisons (theory vs. simulation,
# two parameter values, etc). Pixel-sampled directly from the user's own
# reference figures -- not a generic default.
COLORS = {
    "blue": "#2E5C8A",
    "red": "#A83232",
    "black": "#000000",
}
CYCLE = [COLORS["blue"], COLORS["red"]]

# --- QUALITATIVE: Paul Tol's colorblind-safe "muted" scheme, for 3+
# categories with NO natural order. Use in this order; don't reorder, the
# scheme is optimized as a sequence (Tol, SRON/EPS/TN/09-002).
QUALITATIVE = ["#332288", "#88CCEE", "#44AA99", "#117733",
               "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"]

# --- SEQUENTIAL / DIVERGING colormaps for continuous data.
# Sequential: for *ordered* categories (a parameter sweep), don't reach for
# QUALITATIVE -- sample N evenly-spaced colors along this cmap instead, e.g.
#   colors = plt.cm.viridis(np.linspace(0.1, 0.9, n))
# This is what the reference figure with the swept parameter actually does.
SEQUENTIAL_CMAP = "viridis"        # or "cividis" -- both colorblind-safe
# Diverging: for signed data where zero/the median is meaningful (heatmaps
# of a signed quantity, residuals, correlation/covariance).
DIVERGING_CMAP = "RdBu_r"          # or "coolwarm"

# Standard LaTeX article text width in points, for common templates.
# \showthe\textwidth in the .tex file gives the exact number -- ask the user
# if precision matters (multi-column journals, custom geometry, etc).
TEXTWIDTH_PT = {
    "article_default": 345.0,
    "arxiv_onecolumn": 469.75,
    "revtex_twocolumn": 246.0,
}


def set_style(spines="box"):
    """
    Call once at the top of a figure script, before plt.subplots().

    spines : "box"  -- closed box, inward ticks on all 4 sides (default;
                        matches the user's physics-journal reference figures)
             "open" -- left + bottom only, top/right spines removed (classic
                        minimal look, matplotlib/seaborn-adjacent)
             Ask which one fits a given figure if it's not already clear
             (e.g. from what was used earlier in the same paper/session) --
             don't silently assume. Both are legitimate; they're just
             different conventions.
    """
    assert spines in ("box", "open"), "spines must be 'box' or 'open'"

    rc = {
        # --- typography ---
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "text.usetex": USE_REAL_LATEX,
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.titlesize": 10,

        # --- color ---
        "axes.prop_cycle": mpl.cycler(color=CYCLE),

        # --- lines / markers ---
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2,

        # --- axes / ticks: shared regardless of spine style ---
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.grid": False,          # off by default -- see module docstring
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,

        # --- legend ---
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#333333",
        "legend.handlelength": 1.6,

        # --- figure / save ---
        "figure.dpi": 150,          # on-screen / preview
        "savefig.dpi": 300,         # rasterized elements inside the PDF
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,         # embed fonts as real text, not paths
        "ps.fonttype": 42,
    }

    if spines == "box":
        rc.update({
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.top": True,
            "ytick.right": True,
        })
    else:  # "open"
        rc.update({
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.top": False,
            "ytick.right": False,
        })

    mpl.rcParams.update(rc)


def figsize(width_fraction=1.0, aspect=0.68, template="article_default", n_cols=1):
    """
    Figure size in inches that will render at the right physical size when
    placed in the paper at \\includegraphics[width=<width_fraction>\\textwidth].

    width_fraction : fraction of \\textwidth the figure will occupy in the paper
    aspect         : height / width. ~0.62 (golden ratio) for a single plot,
                      lower (~0.4) for a wide phase-diagram-style plot, higher
                      (~0.9-1.0) for square plots (heatmaps, scatter with equal axes)
    template       : key into TEXTWIDTH_PT, or pass a raw point value instead
    n_cols         : for side-by-side subfigures sharing one \\textwidth, e.g.
                      n_cols=2 for two figures placed next to each other
    """
    pt = TEXTWIDTH_PT.get(template, template) if not isinstance(template, (int, float)) else template
    width_in = pt / 72.27 * width_fraction / n_cols
    return (width_in, width_in * aspect)


def label_line(ax, x, y, text, color, ha="left", va="center", fontsize=9, offset=(0.02, 0)):
    """
    Direct on-plot label instead of a legend entry -- preferred for 1-2
    series (see the "LR+" style callout in the user's reference figures).
    Cuts the reader's round-trip to a legend box for the common case.

    x, y   : data coordinates near the line/feature to label
    offset : (dx, dy) nudge, in *axes-fraction* units of the current view
             limits, so the label sits next to rather than on top of the line
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    dx = offset[0] * (xlim[1] - xlim[0])
    dy = offset[1] * (ylim[1] - ylim[0])
    ax.text(x + dx, y + dy, text, color=color, ha=ha, va=va, fontsize=fontsize)


def savefig(fig, name, outdir=".", also_png=True):
    """
    Save vector PDF (the one that goes in the paper) and optionally a PNG
    preview (for quickly eyeballing in chat / slides). Keep scatter plots
    with >5-10k points as PDF too unless file size becomes a problem -- if
    it does, rasterize just the data layer with ax.set_rasterized(True) on
    the artist, not the whole figure.
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    if also_png:
        fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=200)
