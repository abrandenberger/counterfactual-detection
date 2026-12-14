# Counterfactual detection: code for the paper figures

The COVID figures read `us-counties.csv`, the NYT county-level data.

## Main text

| Figure | Code |
|---|---|
| Fig 3a–d | `tree_simulations/tree_simulations.ipynb` |
| Fig 3e | `tree_simulations/tree_simulations.py` |
| Fig 4 | `clique_simulations/dense_subgraph.ipynb` |
| Fig 5a, 5b | `covid/covid_data_analysis.ipynb` |
| Fig 5c, 5d | `covid/clean_analysis_r1.ipynb` |

## Supplemental Information

| Figure | Code |
|---|---|
| SI Fig 1 | `tree_simulations/tree_simulations.py` |
| SI Fig 2 | `clique_simulations/dense_subgraph.ipynb` |
| SI Fig 3 | `covid/covid_data_analysis.ipynb` (a), `covid/clean_analysis_r1.ipynb` (b–f) |
| SI Table 1 | `covid/clean_analysis_r1.ipynb` |
| SI Fig 4 | `benchmarks/figures/make_fig_covid_r1.py` |
| SI Fig 5 | `benchmarks/scripts/run_seir_comparison.py`, `benchmarks/figures/make_fig_seir.py` |
| SI Fig 6 | `benchmarks/scripts/run_baseline_comparison_synthetic.py`, `benchmarks/figures/make_fig_synthetic.py` |
| SI Fig 7 | `benchmarks/scripts/run_baseline_comparison_tree.py`, `benchmarks/figures/make_fig_tree.py` |
| SI Fig 8 | `benchmarks/scripts/run_runtime_scaling.py`, `benchmarks/figures/make_fig_runtime.py` |

The `benchmarks/` scripts use the `benchmarks/cpd` package. Their saved outputs are in `benchmarks/results/`, and the paper used `--config production`.
