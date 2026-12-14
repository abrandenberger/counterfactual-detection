#!/usr/bin/env python3
"""A-covid-timeline, rebuilt on the detector in clean_analysis_r1.ipynb (R2 Q5).

Same figure as make_fig_covid.py: the date each method flags on the Meade
County and South Dakota statewide series. The analysis follows
clean_analysis_r1.ipynb, ported below (the notebook itself is untouched).
It differs from the old pipeline (run_baseline_comparison_covid.py ->
make_fig_covid.py) in four ways:

* Ours works on the CUMULATIVE count, as the notebook does. It takes k-th
  differences by repeated `.diff()` for k = 2..6, so k is the derivative
  order of the cumulative curve, and each value is dated by the LAST day of
  its stencil. The old pipeline differenced daily counts at ell = 2..5
  (cumulative orders 3..6) and dated each value by its stencil centre.
* |k-th difference| is divided by sqrt(derivative_var(N, k)) and the flagged
  date is the argmax. It counts as a detection only if the peak p-value of
  notebook cell 8 is below ALPHA.
* Nothing is smoothed. The old pipeline gave every method a 3-day trailing
  sum of the statewide series.
* "Statewide" is every row with state == "South Dakota", as in the notebook.
  That keeps the "Unknown"-county rows (cumulative 2 on Aug 25 and 56 on
  Aug 26, absent after), which cpd.covid drops along with the other NaN-fips
  rows, so the statewide daily counts differ from the old ones on Aug 25-27.
  Dropping them would move one date: ours at k=6, Aug 30 -> Aug 29.

The baselines are the cpd.baselines implementations at the settings of
run_baseline_comparison_covid.py. They see the daily counts implied by the
same cumulative series, clipped at 0 because they are Poisson models (Meade
has three correction days of -1 or -2).

Layout and design notes: see make_fig_covid.py. The one layout change is
that its dashed "Aug 26 (reported)" line is gone. That line marked the
manuscript's date for the Meade spike, which the old notebooks dated by the
start of its day; under the report-date dating used here it is Aug 27.

Also writes every flagged date, with our peak statistics, to
results/baselines/covid_comparison_r1.csv.

Usage: new/.venv/bin/python3 new/figures/make_fig_covid_r1.py
"""

import os
import sys
from math import comb

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from paper_style import set_style, figsize, savefig  # noqa: E402
from fig_style import label_of, style_of  # noqa: E402
from cpd.baselines import bocpd, cusum_practical, kernel_cpd, l2_segmentation, windowed_glr  # noqa: E402
from cpd.paths import find_data_file, new_root  # noqa: E402

WINDOW = ("2020-07-01", "2020-09-30")
RALLY = (pd.Timestamp("2020-08-07"), pd.Timestamp("2020-08-16"))

K_LIST = range(2, 7)               # notebook: k_list = np.arange(2, 7)
ALPHA = 0.05                       # not in the notebook, which reports p-values only
WINDOW_CHOICES_DAYS = (7, 14, 21)  # CUSUM / GLR, as in run_baseline_comparison_covid.py

ROW_ORDER = ["derivative", "cusum_practical", "windowed_glr",
             "bocpd", "l2_segmentation", "kernel_cpd"]


# ------------------------------------------------ clean_analysis_r1.ipynb ----

def cumulative_cases(df, county=None):
    """Cell 1: cumulative cases summed over South Dakota (or one of its
    counties) by date, restricted to WINDOW."""
    sel = df.loc[df["state"] == "South Dakota"]
    if county is not None:
        sel = sel.loc[sel["county"] == county]
    s = sel.groupby("date")["cases"].sum()
    s.sort_index(inplace=True)
    s = s[WINDOW[0]:WINDOW[1]]
    s.index = pd.to_datetime(s.index)
    return s


def derivative(s, k):  # s is a pandas series
    for i in range(k):
        s = s.diff().dropna()
    return s


def derivative_var(a, k):  # note: need k >= 2 for this to make sense
    a = np.array(a)
    conv_array = np.array([0] * k)
    for i in range(1, k):
        sign = 1 if i % 2 == 1 else -1
        conv_array[i] = comb(k - 1, i) ** 2 + sign * comb(k - 1, i)
    result = np.convolve(a, conv_array, mode="same")
    return result[k:]


def peak_comparison(a, radius):  # a is a numpy array
    a = np.abs(np.array(a))
    max_val = np.max(a)
    max_idx = np.argmax(a)
    ratio1 = 0
    ratio2 = 0
    if max_idx > radius:
        max1 = np.max(a[:max_idx - radius])
        ratio1 = max_val / max1
    if max_idx < len(a) - 1 - radius:
        max2 = np.max(a[max_idx + radius:])
        ratio2 = max_val / max2
    if ratio1 == 0: return ratio2
    if ratio2 == 0: return ratio1
    if ratio1 > 0 and ratio2 > 0: return min(ratio1, ratio2)


def detect(cum, k):
    """Cells 7-8 for one k: flagged date, peak ratio, significance, p-value."""
    normalized = derivative(cum, k) / np.sqrt(derivative_var(cum, k))
    radius = max(k, 7)
    n = len(normalized)
    loc = int(np.abs(normalized).argmax())
    peak = normalized.values[loc]
    # null sample: every k-th value outside +-radius of the peak
    left = np.arange(0, loc - radius, k)
    right = np.arange(loc + radius + 1, n, k)
    non_peak = np.concatenate([normalized.values[left], normalized.values[right]])
    mean, std = np.mean(non_peak), np.std(non_peak)
    # Cell 8 evaluates this at np.abs(normalized.max()), which is not the peak
    # when the peak is negative; the peak itself is used here.
    z = np.abs(peak - mean) / std
    p_val = len(non_peak) * 2 * norm.sf(z)  # first-order form, as in cell 8
    return dict(date=normalized.index[loc],
                peak_ratio=peak_comparison(normalized, radius),
                significance=np.abs(peak) / std, p_val=p_val)


# -------------------------------------------------------------- baselines ----

def run_baselines(counts, dates):
    """(method, setting, date) for every baseline setting that flags a date."""
    runs = []
    for w in WINDOW_CHOICES_DAYS:
        runs.append(("cusum_practical", f"window={w}d", cusum_practical(counts, 1.0, window=w)))
        runs.append(("windowed_glr", f"window={w}d", windowed_glr(counts, 1.0, window=w)))
    runs.append(("bocpd", "default", bocpd(counts, 1.0, hazard_mean_time=float(len(counts)))))
    runs.append(("l2_segmentation", "default", l2_segmentation(counts, 1.0)))
    runs.append(("kernel_cpd", "default", kernel_cpd(counts, 1.0)))

    out = []
    for method, setting, r in runs:
        if r.t_hat is None:
            continue
        i = min(max(int(round(r.t_hat)), 0), len(dates) - 1)
        out.append((method, setting, dates[i]))
    return out


def analyze(name, cum):
    """Every method's flagged date on one cumulative series."""
    rows = []
    for k in K_LIST:
        d = detect(cum, k)
        rows.append(dict(series=name, method="derivative", setting=f"k={k}", **d,
                         detected=d["p_val"] < ALPHA))

    daily = cum.diff().dropna().clip(lower=0)
    for method, setting, date in run_baselines(daily.to_numpy(dtype=float), daily.index):
        rows.append(dict(series=name, method=method, setting=setting, date=date,
                         detected=True))

    return daily, pd.DataFrame(rows)


def report(tab):
    show = pd.DataFrame({
        "method": tab["method"] + " (" + tab["setting"] + ")",
        "date": tab["date"].dt.strftime("%Y-%m-%d"),
        "peak ratio": tab["peak_ratio"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}"),
        "significance": tab["significance"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}"),
        "p-value": tab["p_val"].map(lambda v: "" if pd.isna(v) else f"{v:.1e}"),
    })
    print(show.to_string(index=False))
    missed = tab[~tab["detected"]]
    if len(missed):
        print(f"  not drawn (p >= {ALPHA}): " + ", ".join(missed["setting"]))
    print()


# ----------------------------------------------------------------- figure ----

def draw_series_panel(ax, x, y, color, ylabel):
    # neutral grey, not the "ours" red: this is the data every method sees
    ax.fill_between(x, 0, y, color=color, alpha=0.20, linewidth=0)
    ax.plot(x, y, color=color, lw=0.9)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.tick_params(labelbottom=False, labelsize=8)
    ax.set_ylim(bottom=0)


def draw_method_panel(ax, tab):
    grouped = tab[tab["detected"]].groupby("method")["date"].apply(list).to_dict()
    rows = [m for m in ROW_ORDER if m in grouped]
    # ours at the top of the panel
    ypos = {m: len(rows) - 1 - i for i, m in enumerate(rows)}

    for m in rows:
        y = ypos[m]
        ds = sorted(grouped[m])
        st = style_of(m)
        ax.plot(ds, [y] * len(ds), linestyle="none", color=st["color"],
                marker=st["marker"], markersize=st["markersize"] + 0.6,
                markeredgecolor="white", markeredgewidth=0.5, zorder=st["zorder"])

    ax.set_yticks([ypos[m] for m in rows])
    ax.set_yticklabels([label_of(m) for m in rows], fontsize=8.2)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    # categorical y: drop the minor ticks paper_style turns on globally
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.tick_params(axis="y", which="both", length=0)


def annotate_refs(ax, top_label=False):
    ax.axvspan(RALLY[0], RALLY[1], color="0.55", alpha=0.16, linewidth=0, zorder=0)
    if top_label:
        ax.text(RALLY[0] + (RALLY[1] - RALLY[0]) / 2, 1.04, "rally",
                transform=ax.get_xaxis_transform(), fontsize=7.6,
                color="0.3", ha="center", va="bottom")


def main():
    df = pd.read_csv(find_data_file("us-counties.csv"),
                     usecols=["date", "county", "state", "cases"])

    results = {}
    for key, name, county in (("meade", "Meade County", "Meade"),
                              ("sd", "South Dakota statewide", None)):
        cum = cumulative_cases(df, county)
        daily, tab = analyze(name, cum)
        results[key] = (daily, tab)
        print(f"=== {name}, unsmoothed ({cum.index[0].date()} to {cum.index[-1].date()}) ===")
        report(tab)

    outdir = os.path.join(new_root(), "results", "baselines")
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, "covid_comparison_r1.csv")
    out = pd.concat([results["meade"][1], results["sd"][1]], ignore_index=True)
    out.assign(date=out["date"].dt.strftime("%Y-%m-%d")).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")

    set_style(spines="box")
    fig = plt.figure(figsize=figsize(width_fraction=1.0, aspect=1.16))
    gs = GridSpec(4, 1, figure=fig, height_ratios=[1.0, 2.3, 1.0, 2.3],
                  hspace=0.16)
    ax_mc = fig.add_subplot(gs[0])
    ax_mm = fig.add_subplot(gs[1], sharex=ax_mc)
    ax_sc = fig.add_subplot(gs[2], sharex=ax_mc)
    ax_sm = fig.add_subplot(gs[3], sharex=ax_mc)

    daily, tab = results["meade"]
    draw_series_panel(ax_mc, daily.index, daily.values, "0.35", "Meade\ndaily cases")
    draw_method_panel(ax_mm, tab)

    daily, tab = results["sd"]
    draw_series_panel(ax_sc, daily.index, daily.values, "0.35", "S. Dakota\ndaily cases")
    draw_method_panel(ax_sm, tab)

    for ax, top in ((ax_mc, True), (ax_mm, False), (ax_sc, False), (ax_sm, False)):
        annotate_refs(ax, top_label=top)
    for ax in (ax_mm, ax_sc):
        ax.tick_params(labelbottom=False)

    ax_sm.xaxis.set_major_locator(mdates.MonthLocator())
    ax_sm.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    ax_sm.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=(15,)))
    ax_sm.set_xlim(pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1]))
    ax_sm.tick_params(axis="x", labelsize=8.5)

    # panel tags, so the caption can refer to (a)/(b)
    ax_mc.text(0.008, 1.05, "(a)", transform=ax_mc.transAxes,
               fontsize=9, va="bottom", ha="left")
    ax_sc.text(0.008, 1.02, "(b)", transform=ax_sc.transAxes,
               fontsize=9, va="bottom", ha="left")

    savefig(fig, "taskA-covid-timeline-r1", outdir=HERE)
    print("wrote taskA-covid-timeline-r1.pdf/.png")


if __name__ == "__main__":
    main()
