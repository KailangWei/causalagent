# CausalAgent

CausalAgent estimates causal effects from observational data when the causal
assumptions come from imperfect sources: graphs proposed by LLMs, experts or discovery
algorithms, or covariate sets paired with estimators. Each proposal is turned into an
executable plan and tested against the data before it can contribute to an estimate.
Plans that fail are repaired using the test diagnostics, plans that pass are combined,
and a decision is reported only when the combined interval excludes the decision
threshold.

<p align="center"><img src="docs/assets/framework.png" width="760" alt="CausalAgent architecture"></p>

## Motivation

Executing a proposed causal graph without checking it can lead to confident but wrong
decisions. Placebo and random-common-cause refuters check numerical stability, not
identification. Whole-graph scores reward graphs that fit well overall even when the
edges that matter for the query are wrong. CausalAgent tests the assumptions each plan
actually uses to identify the queried effect, and uses the outcome of those tests to
decide what to repair, what to keep and whether to decide at all.

## What is included

Verification
* L1, structural: exact F tests of the local Markov conditions of the identification
  core (`T`, `Y`, their parents, the optimal adjustment set and the causal nodes),
  combined with Simes' procedure. Modes `core`, `ancestral` and `global`.
* L2, identification: the identification-consistency test (ICT). A correct graph implies
  several valid adjustment sets, which must give the same effect; ICT compares them with
  a Wald test built from the joint influence functions of the estimators. For covariate-set
  plans the comparison is against the maximal pre-treatment set, using doubly robust
  estimators, and negative-control outcomes can be added.
* L3, estimation: agreement with a doubly robust estimate on the same adjustment set, and
  an overlap check.

Repair and aggregation
* Graph plans are repaired by adding, deleting or reversing edges where the tests point.
  An edit is kept only if it lowers a penalised likelihood plus a prior estimated from the
  proposals, so the data settle which edges exist and the proposals settle the directions
  the data cannot identify.
* Covariate-set plans are repaired by adding omitted covariates, trimming comparison units
  with low propensity (ATT) or switching to AIPW.
* The estimate is the median of the verified plans; its standard error adds their spread
  (MAD). The decision is act, do not act, or abstain.

Interfaces
* Proposers: `LLMGraphProposer` (wraps any `llm(prompt) -> str` function), `PCProposer`,
  `NoisyExpertProposer`, `StaticProposer` and `EnsembleProposer`.
* Custom checks, e.g. background knowledge such as forbidden edges.
* Results with a per-plan audit trail (initial and final tests, edits, adjustment set),
  exportable as text or JSON.
* A command-line interface.

Benchmarks
* The graph benchmark on four bnlearn networks, loaders for IHDP and LaLonde, and the
  baselines used for comparison: self-consistency, BIC selection, permutation
  falsification, DoWhy-style refuters, PC-IDA, PC-SEM-Refine and VGMA-Repair.

## Documentation

* [Concepts](docs/concepts.md): plans, certificates, the three verification levels, repair and consensus
* [User guide](docs/user_guide.md): API, graph formats, proposers, custom checks, CLI, benchmarks
* [Experiments](docs/experiments.md): scripts, reference results, validation
* [Examples](examples/): quick start, LLM proposer, LaLonde, custom checks, benchmark

## Installation

```bash
git clone <repository-url> causalagent && cd causalagent
pip install -e .                 # core: numpy, scipy, scikit-learn, pandas
pip install -e ".[all]"          # + causal-learn, pgmpy, causaldata, networkx, dev tools
```

| Extra | Adds | Needed for |
|---|---|---|
| `discovery` | causal-learn | `PCProposer`, PC-based baselines, the graph benchmark |
| `datasets` | pgmpy, causaldata | `load_lgbn`, `load_lalonde` |
| `graphs` | networkx | passing `networkx.DiGraph` candidates |
| `experiments` | the above + matplotlib | running the experiment scripts |
| `dev` | pytest, pytest-cov, ruff, build | development |

Python 3.10 or newer is required.

## Quick start

```python
import numpy as np, pandas as pd
from causalagent import CausalAgent

rng = np.random.default_rng(0); n = 3000
Z, W = rng.normal(size=n), rng.normal(size=n)
T = 0.8 * Z + rng.normal(size=n)
M = 0.7 * T + rng.normal(size=n)
Y = 0.5 * M + 0.6 * Z + 0.4 * W + rng.normal(size=n)          # true effect of T on Y: 0.35
df = pd.DataFrame(dict(Z=Z, W=W, T=T, M=M, Y=Y))

candidates = ["Z -> T\nZ -> Y\nT -> M\nM -> Y\nW -> Y",        # correct
              "Z -> T\nT -> M\nM -> Y\nW -> Y",                # misses Z -> Y
              "Z -> T\nT -> Y\nW -> Y"]                        # misses the mediator and Z -> Y
result = CausalAgent(alpha=0.05).run(df, candidates, treatment="T", outcome="Y",
                                     candidate_names=["expert", "llm-1", "llm-2"])
print(result.summary())
```

```text
CausalAgent result: total effect of T on Y
  estimate     : 0.3435
  95% interval : [0.3049, 0.3822]
  decision     : act (threshold 0)
  verified     : 3/3 plans

   #  plan                   status       estimate      s.e.  checks / repairs
   0  expert                 verified       0.3435    0.0197  L1:local-Markov=0.698, L2:ICT=0.67
   1  llm-1                  repaired       0.3435    0.0197  L1:local-Markov=0.698, L2:ICT=0.67  | +(Z -> Y)
   2  llm-2                  repaired       0.3435    0.0197  L1:local-Markov=1, L2:ICT=0.67  | +(Z -> Y)
```

Both flawed candidates fail L1 and ICT at first (p < 1e-90). The repair step adds the
missing confounding edge `Z -> Y`, after which they pass. The record of each plan is in
`result.plans[k]` (`initial_checks`, `checks`, `edits`, `adjustment_set`), and
`result.to_json()` exports everything.

Graphs can be given as `"A -> B"` strings, `(parent, child)` name pairs,
`{child: [parents]}` mappings, adjacency matrices or `networkx.DiGraph` objects, or
generated by a proposer:

```python
from causalagent import EnsembleProposer, LLMGraphProposer, PCProposer

llm = LLMGraphProposer(my_llm, descriptions={"T": "training", "Y": "earnings"}, n_samples=5)
pool = EnsembleProposer(llm, PCProposer(), majority_of=[0])   # LLM samples + majority + PC
result = CausalAgent().run(df, pool, "T", "Y")
```

`my_llm` is any function that maps a prompt to the model's text answer. The parser
accepts arrow lists, numbered or bulleted lists and JSON edge lists, matches variable
names case-insensitively and removes cycles.

### Covariate-set plans (binary treatment)

```python
from causalagent import AdjustmentPlan, TabularCausalAgent

plans = [AdjustmentPlan(["age", "educ"], "Reg"),
         AdjustmentPlan(["age", "educ", "re74", "re75"], "AIPW")]
result = TabularCausalAgent(estimand="ATT").run(
    df, "treat", "re78", plans,
    reference_covariates=all_pre_treatment_columns,
    negative_controls={"re75": ["re75", "u75"]})       # pseudo-outcome -> columns to drop
```

Estimators: ATE `OLS`, `IPW`, `AIPW`, `DML`, `T-learner`; ATT `Reg`, `IPW`, `AIPW`, `Match`.

### Background knowledge and custom checks

```python
from causalagent import CausalAgent, CheckResult, forbidden_edge_check

def my_check(ctx):                      # ctx: data, adjacency, treatment, outcome, adjustment sets
    return CheckResult("my-check", p_value=1.0)

agent = CausalAgent(checks=[forbidden_edge_check("Y", "T"), my_check])
```

### Command line

```bash
causalagent graph --data obs.csv --treatment T --outcome Y \
    --candidate expert.txt --candidate llm.txt --json report.json
causalagent tabular --data jobs.csv --treatment treat --outcome re78 --estimand ATT \
    --plans plans.json --negative-control re75=re75,u75,re75sq
causalagent benchmark --network ecoli70 --seeds 2
```

## Choosing the verifier mode

`verifier_mode="core"` (the default) tests only the identification core. It is the
fastest mode and was the most accurate in the benchmarks, where every candidate graph
covers all variables. A variable that a candidate leaves completely unconnected (for
example a confounder an LLM forgot) lies outside the candidate's ancestral region and is
not tested in this mode. If that can happen, use `verifier_mode="global"`, which tests
every node and repairs such omissions (see `examples/04_custom_checks.py` and
`tests/test_agent_graph.py::test_global_mode_handles_disconnected_confounder`).

## Benchmark results

Mean relative error (capped at 2) of total-effect estimates on 170 causal queries over
four real-world Bayesian network structures (bnlearn) with imperfect graph proposals
(n = 2000, five proposals with 30% edge errors). See
[`docs/experiments.md`](docs/experiments.md) for the full set of experiments.

| Method | ecoli70 | magic-niab | magic-irri | arth150 | all | sign acc. | harmful decisions |
|---|---|---|---|---|---|---|---|
| Direct (execute first proposal) | 0.557 | 0.562 | 0.331 | 0.612 | 0.508 | 0.729 | 1.2% |
| PC-IDA | 0.885 | 0.524 | 0.766 | 0.765 | 0.772 | 0.688 | 5.9% |
| Self-consistency / BIC / permutation falsification | 0.166 | 0.134 | 0.181 | 0.158 | 0.164 | 0.929 | 0% |
| PC-SEM-Refine | 0.772 | 0.540 | 0.511 | 0.832 | 0.686 | 0.612 | 1.8% |
| VGMA-Repair | 0.296 | 0.155 | 0.147 | 0.237 | 0.218 | 0.924 | 1.2% |
| CausalAgent | 0.088 | 0.134 | 0.072 | 0.094 | 0.091 | 1.000 | 0% |
| Oracle (true graph) | 0.082 | 0.083 | 0.058 | 0.086 | 0.076 | 1.000 | 0% |

The 95% intervals of CausalAgent cover the true effect in 95.3% of the queries; the
figure for self-consistency is 83.5%. On the LaLonde job-training data (NSW treated vs.
CPS comparison group), executing the first proposal yields −2.95 thousand US dollars and
recommends rejecting a programme that raised earnings. After verification and repair of
the 20 candidate plans, CausalAgent estimates 1.83 (95% interval 0.32 to 3.34); the
experimental benchmark is 1.79 (`examples/03_lalonde_tabular.py`).

## Repository layout

```
src/causalagent/
  agents/        CausalAgent (graph plans), TabularCausalAgent (covariate-set plans), engines
  verify/        L1 local Markov verifier, ICT, custom-check interface
  proposers/     LLM, PC, simulated-expert, static and ensemble proposers
  baselines/     selection, refutation, PC-IDA, PC-SEM-Refine, VGMA-Repair
  benchmarks/    graph benchmark harness and metrics
  datasets/      loaders for bnlearn networks, IHDP and LaLonde (downloaded on demand)
  estimators.py  ATE/ATT estimators with influence functions
  adjustment.py  canonical and optimal adjustment sets
  consensus.py   verified consensus and selective decision rule
  results.py     AgentResult / PlanOutcome / CheckResult / Edit
  cli.py         command-line interface
examples/        runnable examples
experiments/     scripts for all experiments, with reference results
tests/           unit, calibration, CLI and regression tests
docs/            concepts, user guide and reproduction guide
```

## Testing

```bash
pip install -e ".[dev,discovery,datasets]"
pytest                       # the regression test is skipped if causal-learn is missing
pytest --cov=causalagent     # coverage report
ruff check src tests experiments
```

## License

MIT, see [LICENSE](LICENSE). The benchmark datasets are not redistributed: the loaders
download them from their original sources (bnlearn via pgmpy, the Dragonnet IHDP
replications, causaldata and MatchIt), which have their own licences.
