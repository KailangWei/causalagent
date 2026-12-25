# Experiments

The scripts in [`experiments/`](../experiments) run the full evaluation: the graph
benchmark, the ablations, the repair-strategy comparison, the robustness and sensitivity
studies, IHDP and LaLonde. They call the same engines (`GraphEngine`, `TabularEngine`)
as the public API.

## Setup

```bash
pip install -e ".[experiments]"        # causal-learn, pgmpy, causaldata, matplotlib
export CAUSALAGENT_DATA=~/.causalagent_data   # optional cache location
```

Data are downloaded on first use:

* the bnlearn networks are built with pgmpy;
* IHDP comes from the Dragonnet repository;
* NSW/CPS come from causaldata;
* NSW–PSID comes from MatchIt.

## Option A: regenerate the tables from the reference results (minutes)

`experiments/reference_results/` contains the raw per-query and per-replication outputs
of a full run (3.7 MB of CSV).

```bash
cd experiments
cp -r reference_results results
python analysis/figures.py && python analysis/base_tables.py && python analysis/summary_tables.py
```

The summary tables are written to `tables/summary.json` and the figures to `figures/`.

## Option B: run everything (several hours on one core)

```bash
bash experiments/run_all.sh
```

| Script | Experiments |
|---|---|
| `exp_graph.py` | graph benchmark with the selection, discovery and refutation baselines; ablations; robustness and sensitivity runs |
| `exp_repair.py` | PC-SEM-Refine, VGMA-Repair (budgets 11, 25 and 50), the sample-split variant, and repair statistics |
| `diag_refine.py` | structural diagnostics of refined and repaired graphs inside the query region |
| `exp_ihdp.py` | IHDP with random and targeted proposer errors |
| `exp_lalonde.py` | LaLonde NSW–CPS and NSW–PSID, full samples and bootstrap decisions |
| `analysis/*.py` | metrics, tables and figures |

All seeds are fixed, so the data, query selection, proposals and bootstrap resamples are
identical on every run.

## Validation

Rerunning the scripts with this release gives the reference results:

| Experiment | Rows compared | Max. absolute difference |
|---|---|---|
| Graph benchmark, ecoli70 seed 0, all 19 methods | 190 | 1.3e-14 (identical decisions) |
| Repair strategies and variants, ecoli70 seed 0 | 100 | 0 |
| IHDP, replications 1–2, both regimes | 68 | 1.9e-14 |
| LaLonde NSW–PSID, all 15 methods | 15 | 1.8e-12 |
| Summary tables regenerated from `reference_results/` | 13 tables | identical |

`tests/test_regression.py` repeats the first check through the public benchmark API.

**NSW–CPS.** After trimming comparison units with propensity below 0.05, the Gram matrix
of the regression-imputation ATT estimator is numerically singular (condition number
about 1e15). Its pseudo-inverse therefore depends on the floating-point backend when
NumPy's default cutoff is used. This release fixes the cutoff (`RCOND = 1e-10` in
`causalagent/estimators.py`), so the result is identical across platforms. With it, the
CausalAgent estimate on NSW–CPS is 1.83 thousand US dollars (95% interval 0.32 to
3.34; experimental benchmark 1.79), and the decision is to adopt the programme. The
reference files `exp4_lalonde_CPS_*.csv` come from a run with the default cutoff (2.06,
interval 0.70 to 3.42, same decision). All other NSW–CPS estimates, including every
baseline, are unchanged.

## Runtime (single core)

| Part | Approximate time |
|---|---|
| Graph benchmark with permutation falsification | 30 min |
| Repair strategies (three budgets) | 15 min |
| Robustness and sensitivity | 40 min |
| IHDP, 2 × 50 replications | 1–2 h |
| LaLonde, PSID (40 bootstraps) and CPS (10 bootstraps) | 1–1.5 h |
