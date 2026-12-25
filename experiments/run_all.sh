#!/usr/bin/env bash
# Run every experiment (single CPU core; several hours in total).
# Results go to experiments/results/, tables and figures to experiments/tables|figures/.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
P="python -W ignore"
V="CausalAgent;CA w/o L2 (ICT);CA w/o L1 (LMC);CA w/o repair"

# 1. Graph benchmark: baselines, ablations and repair strategies
$P exp_graph.py  --seeds 5 --out results/exp1_main.csv
$P exp_repair.py --seeds 5 --budgets 11,25,50 --pcsem_grid --out results/rep_main.csv
$P diag_refine.py

# 2. Robustness: latent variables and Laplace errors
$P exp_graph.py  --seeds 3 --no_global --hide 0.1 --variants "$V" --out results/exp5_hide0.1.csv
$P exp_repair.py --seeds 3 --no_split --budgets 25 --hide 0.1 --out results/rep_hide0.1.csv
$P exp_graph.py  --seeds 3 --no_global --noise laplace --variants "$V" --out results/exp5_laplace.csv
$P exp_repair.py --seeds 3 --no_split --budgets 25 --noise laplace --out results/rep_laplace.csv

# 3. Sensitivity to n, rho, K and alpha on ecoli70 and magic-niab
NETS=ecoli70,magic-niab
for n in 500 1000 5000; do
  $P exp_graph.py  --nets $NETS --seeds 3 --no_global --n $n --variants "$V" --out results/sens_n$n.csv
  $P exp_repair.py --nets $NETS --seeds 3 --no_split --budgets 25 --n $n --out results/rep_sens_n$n.csv
done
for r in 0.1 0.2 0.4 0.5; do
  $P exp_graph.py  --nets $NETS --seeds 3 --no_global --rho $r --variants "$V" --out results/sens_rho$r.csv
  $P exp_repair.py --nets $NETS --seeds 3 --no_split --budgets 25 --rho $r --out results/rep_sens_rho$r.csv
done
for k in 1 3 9; do
  $P exp_graph.py  --nets $NETS --seeds 3 --no_global --K $k --variants "$V" --out results/sens_K$k.csv
  $P exp_repair.py --nets $NETS --seeds 3 --no_split --budgets 25 --K $k --out results/rep_sens_K$k.csv
done
for a in 0.01 0.1; do
  $P exp_graph.py --nets $NETS --seeds 3 --no_global --alpha $a --variants "$V" --out results/sens_alpha$a.csv
done

# 4. IHDP and LaLonde
$P exp_ihdp.py --reps 50 --regime random   --out results/exp3_ihdp_random.csv
$P exp_ihdp.py --reps 50 --regime targeted --out results/exp3_ihdp_targeted.csv
$P exp_lalonde.py --samples PSID --boot 40 --out results/exp4_lalonde
$P exp_lalonde.py --samples CPS  --boot 10 --out results/exp4_lalonde

# 5. Tables and figures
$P analysis/figures.py
$P analysis/base_tables.py
$P analysis/summary_tables.py
echo "done: see experiments/tables and experiments/figures"
