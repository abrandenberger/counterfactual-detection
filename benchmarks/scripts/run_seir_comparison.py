#!/usr/bin/env python3
"""Task B.2 / R1 Q7: SEIR vs SI, on the SAME graph, with a super-spreader hub.

DESIGN (corrected). For every (D, trial), SI and SEIR are given generators with
identical seeds, so they share the graph, the hub, and the initial seeds and
differ ONLY in the process. `run_trial` checks the shared hub and refuses to
continue if the pairing ever breaks.

The first version of this script compared SEIR on G(n, 3/n) against SI on the
paper's binary tree. That changed the process and the graph at once, so none
of its SI-vs-SEIR differences could be attributed to either. The tree is still
run below, but only as a labelled reference for the paper's own model.

Why not SEIR on the tree itself: a tree has one path to each vertex, so under
SEIR a layer-18 vertex is reached with probability (beta/(beta+gamma))^18,
which is 7e-4 at gamma=0.5. The last-layer super-spreader is then almost never
infected. SEIR only works on the tree when recovery is too slow to matter.

Recorded per trial:
  SEIR  error for S->E (default observable), E->I, and the cross-check
        S->E + reporting_delay(mean 1/sigma, CV 1)
  SI    error for S->E (E->I is identical: no latent stage)
  both  realized hub secondary cases, infected count, t*, t_max, and the
        chance level E|U - t*| for U uniform on [0, t_max]. The processes have
        different durations, so their absolute errors are only comparable
        alongside their own chance levels.

Usage: python3 new/scripts/run_seir_comparison.py [--config pilot|production]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpd.detect import binned_counts, discrete_derivative  # noqa: E402
from cpd.paths import new_root  # noqa: E402
from cpd.perturb import reporting_delay  # noqa: E402
from cpd.simulate import simulate_seir_hub, simulate_si_hub, simulate_tree  # noqa: E402

ELL_VALUES = (2, 3, 5)
D_VALUES = (0, 1000, 2000, 4000, 8000, 16000, 32000)
DELTA = 0.2
BETA, GAMMA, SIGMA, DEG = 1.0, 0.5, 1.0, 3.0
TRACE_D = 8000

CONFIGS = {"pilot": dict(n=20_000, n_trials=6),
           "production": dict(n=100_000, n_trials=40)}


def rng_for(seed: int, *key: int) -> np.random.Generator:
    """Independent, order-free streams: the same key always gives the same
    stream, so results do not depend on worker scheduling, and SI and SEIR
    given the same key share their graph, hub, and seeds."""
    return np.random.default_rng(np.random.SeedSequence([seed, *key]))


def estimates(times, delta, t_max, ell_values=ELL_VALUES):
    counts, _ = binned_counts(times, delta, t_max=t_max)
    out = []
    for ell in ell_values:
        v, ts = discrete_derivative(counts, delta, ell, align="center")
        out.append(np.nan if v.size == 0
                   else float(ts[int(np.argmax(np.abs(v)))]))
    return out


# Window around t* that counts as "the burst" for the margin diagnostic. The
# hub's leaves are infected at t* + Exp(beta), and the ell=5 stencil spans
# 5*delta = 1 time unit, so the spike lives well inside [t*-1, t*+2].
BURST_PRE, BURST_POST = 1.0, 2.0


def detect(times, t_max, ref, ell_values=ELL_VALUES):
    """Per ell: |t_hat - t*|, the spike near t*, and the tallest rival elsewhere.

    argmax picks the burst exactly when the spike beats every other bin, so
    spike / rival is the deciding margin. It is recorded so that an SI-vs-SEIR
    gap can be put down to the burst (spike) or the background (rival) from
    measurement rather than guesswork.
    """
    counts, _ = binned_counts(times, DELTA, t_max=t_max)
    errs, spikes, rivals = [], [], []
    for ell in ell_values:
        v, ts = discrete_derivative(counts, DELTA, ell, align="center")
        if v.size == 0:
            errs.append(np.nan), spikes.append(np.nan), rivals.append(np.nan)
            continue
        mag = np.abs(v)
        errs.append(abs(float(ts[int(np.argmax(mag))]) - ref))
        near = (ts >= ref - BURST_PRE) & (ts <= ref + BURST_POST)
        spikes.append(float(mag[near].max()) if near.any() else np.nan)
        rivals.append(float(mag[~near].max()) if (~near).any() else np.nan)
    return errs, spikes, rivals


def chance(t_star: float, t_max: float) -> float:
    """Expected |U - t*| for U uniform on [0, t_max]: the no-information floor."""
    ts = min(max(t_star, 0.0), t_max)
    return (ts ** 2 + (t_max - ts) ** 2) / (2.0 * t_max)


def run_trial(task):
    n, D, di, tr, seed = task
    seir = simulate_seir_hub(n, D, d=DEG, beta=BETA, gamma=GAMMA, sigma=SIGMA,
                             rng=rng_for(seed, di, tr, 0))
    si = simulate_si_hub(n, D, d=DEG, beta=BETA, rng=rng_for(seed, di, tr, 0))
    if seir.hub_node != si.hub_node:
        raise RuntimeError(f"pairing broken at D={D}, trial={tr}: "
                           f"hubs {seir.hub_node} vs {si.hub_node}")

    tmax_seir = float(seir.onset_times[-1])
    tstar_seir = seir.hub_onset
    xchk = reporting_delay(seir.exposure_times, 1.0 / SIGMA, 1.0,
                           rng=rng_for(seed, di, tr, 1))
    tmax_si = float(si.exposure_times[-1])
    tstar_si = si.hub_onset

    seir_exp, seir_spike, seir_rival = detect(seir.exposure_times, tmax_seir, tstar_seir)
    si_err, si_spike, si_rival = detect(si.exposure_times, tmax_si, tstar_si)

    return dict(
        di=di, tr=tr,
        seir_exp=seir_exp,
        seir_ons=detect(seir.onset_times, tmax_seir, tstar_seir)[0],
        seir_xchk=detect(xchk, tmax_seir, tstar_seir)[0],
        si=si_err,
        seir_spike=seir_spike, seir_rival=seir_rival,
        si_spike=si_spike, si_rival=si_rival,
        sec_seir=seir.hub_secondary, sec_si=si.hub_secondary,
        ninf_seir=seir.n_infected, ninf_si=si.n_infected,
        tstar_seir=tstar_seir, tstar_si=tstar_si,
        tmax_seir=tmax_seir, tmax_si=tmax_si,
        chance_seir=chance(tstar_seir, tmax_seir),
        chance_si=chance(tstar_si, tmax_si),
    )


def trace(counts_times, t_star):
    t_max = float(counts_times[-1])
    c, g = binned_counts(counts_times, DELTA, t_max=t_max)
    d2, ts2 = discrete_derivative(c, DELTA, 2, align="center")
    d5, ts5 = discrete_derivative(c, DELTA, 5, align="center")
    return dict(counts=c, grid=g, d2=d2, ts2=ts2, d5=d5, ts5=ts5, tstar=t_star)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(CONFIGS), default="pilot")
    ap.add_argument("--outdir", default=os.path.join(new_root(), "results", "seir"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    n, n_trials = cfg["n"], cfg["n_trials"]
    os.makedirs(args.outdir, exist_ok=True)

    nD, nL = len(D_VALUES), len(ELL_VALUES)
    shape_e, shape_s = (nL, nD, n_trials), (nD, n_trials)
    per_ell = ("seir_exp", "seir_ons", "seir_xchk", "si",
               "seir_spike", "seir_rival", "si_spike", "si_rival")
    arr = {k: np.full(shape_e, np.nan) for k in per_ell}
    arr.update({k: np.full(shape_s, np.nan) for k in (
        "sec_seir", "sec_si", "ninf_seir", "ninf_si", "tstar_seir", "tstar_si",
        "tmax_seir", "tmax_si", "chance_seir", "chance_si")})

    print(f"config={args.config}  n={n}  trials={n_trials}  delta={DELTA}  "
          f"workers={args.workers}")
    print(f"SEIR: beta={BETA} gamma={GAMMA} sigma={SIGMA} mean_deg={DEG}  "
          f"R0={DEG * BETA / (BETA + GAMMA):.2f}.  SI: same graph, same hub, "
          f"no latency, no recovery.\n")
    print("  err = mean |t_hat - t*|, S->E, ell=2/3/5;  chance in brackets")

    tasks = [(n, D, di, tr, args.seed) for di, D in enumerate(D_VALUES)
             for tr in range(n_trials)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_trial, tasks, chunksize=1):
            di, tr = res["di"], res["tr"]
            for k in per_ell:
                arr[k][:, di, tr] = res[k]
            for k in shape_keys(arr):
                arr[k][di, tr] = res[k]
            if tr == n_trials - 1:
                D = D_VALUES[di]
                print(f"  D={D:6d}  "
                      f"SEIR err=" + " ".join(f"{np.nanmean(arr['seir_exp'][li, di]):5.2f}"
                                              for li in range(nL))
                      + f" [{np.nanmean(arr['chance_seir'][di]):5.2f}]"
                      f"  SI err=" + " ".join(f"{np.nanmean(arr['si'][li, di]):5.2f}"
                                            for li in range(nL))
                      + f" [{np.nanmean(arr['chance_si'][di]):5.2f}]"
                      f"  secondary SEIR/SI={np.nanmean(arr['sec_seir'][di]):7.0f}"
                      f"/{np.nanmean(arr['sec_si'][di]):7.0f}"
                      f"  [{time.perf_counter()-t0:5.1f}s]")

    # The paper's own model, as a labelled reference only -- NOT the control.
    tree_err = np.full((nL, n_trials), np.nan)
    tree_chance = np.full(n_trials, np.nan)
    for tr in range(n_trials):
        t, ss = simulate_tree(18, 10000, 2, rng=rng_for(args.seed, 99, tr))
        est = estimates(t, DELTA, float(t[-1]))
        tree_err[:, tr] = [abs(x - ss) for x in est]
        tree_chance[tr] = chance(ss, float(t[-1]))
    print(f"\n  reference only -- SI on the paper's tree (h=18, D=10000): err="
          + " ".join(f"{np.nanmean(tree_err[li]):5.2f}" for li in range(nL))
          + f" [{np.nanmean(tree_chance):5.2f}]")

    # One PAIRED realization for the trace panels: same graph, same hub.
    seir = simulate_seir_hub(n, TRACE_D, d=DEG, beta=BETA, gamma=GAMMA,
                             sigma=SIGMA, rng=rng_for(args.seed, 777, 0))
    si = simulate_si_hub(n, TRACE_D, d=DEG, beta=BETA, rng=rng_for(args.seed, 777, 0))
    assert seir.hub_node == si.hub_node
    tr_seir = trace(seir.exposure_times, seir.hub_onset)
    tr_si = trace(si.exposure_times, si.hub_onset)

    path = os.path.join(args.outdir, f"seir_{args.config}.npz")
    np.savez_compressed(
        path,
        D_values=np.array(D_VALUES), ell_values=np.array(ELL_VALUES),
        err_seir_exposure=arr["seir_exp"], err_seir_onset=arr["seir_ons"],
        err_seir_crosscheck=arr["seir_xchk"], err_si=arr["si"],
        spike_seir=arr["seir_spike"], rival_seir=arr["seir_rival"],
        spike_si=arr["si_spike"], rival_si=arr["si_rival"],
        burst_window=np.array([BURST_PRE, BURST_POST]),
        secondary_seir=arr["sec_seir"], secondary_si=arr["sec_si"],
        n_infected_seir=arr["ninf_seir"], n_infected_si=arr["ninf_si"],
        tstar_seir=arr["tstar_seir"], tstar_si=arr["tstar_si"],
        tmax_seir=arr["tmax_seir"], tmax_si=arr["tmax_si"],
        chance_seir=arr["chance_seir"], chance_si=arr["chance_si"],
        tree_err=tree_err, tree_chance=tree_chance,
        delta=DELTA, n=n, n_trials=n_trials, beta=BETA, gamma=GAMMA,
        sigma=SIGMA, deg=DEG, seed=args.seed, trace_D=TRACE_D,
        **{f"trace_seir_{k}": v for k, v in tr_seir.items()},
        **{f"trace_si_{k}": v for k, v in tr_si.items()},
    )
    print(f"\nSaved -> {path}   [{time.perf_counter()-t0:.1f}s]")
    return 0


def shape_keys(arr):
    return [k for k, v in arr.items() if v.ndim == 2]


if __name__ == "__main__":
    sys.exit(main())
