# Experiments

Experiment scripts; see [`../docs/experiments.md`](../docs/experiments.md).

```bash
bash run_all.sh                        # everything (several hours)
python exp_graph.py --nets ecoli70 --seeds 1 --out results/quick.csv   # one network, one seed
```

* `reference_results/`: the raw outputs of a full run. Copy them to
  `results/` and run the three scripts in `analysis/` to regenerate every table and
  figure in minutes.
* Common options: `--n` (sample size), `--rho` (proposal error rate), `--K` (number of
  proposals), `--noise gauss|laplace|uniform`, `--hide` (latent fraction), `--alpha`.
