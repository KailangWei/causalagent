# User guide

## 1. Graph plans with `CausalAgent`

```python
from causalagent import CausalAgent

agent = CausalAgent(
    alpha=0.05,              # level of every check
    verifier_mode="core",    # "core" | "ancestral" | "global"
    structural=True,         # L1 local Markov tests
    identification=True,     # L2 ICT
    repair=True,             # verification-guided repair
    use_prior=True,          # proposal-ensemble prior in the repair objective
    max_repair_steps=10,
    aggregate="median",      # "median" | "mean" | "top1"
    z=1.96,                  # 95% intervals and decisions
    checks=[],               # custom checks (section 4)
)
result = agent.run(data, candidates, treatment="T", outcome="Y",
                   threshold=0.0,          # decision threshold c
                   prior_graphs=None,      # default: the candidates themselves
                   candidate_names=None)
```

**Data.** A pandas DataFrame (one column per variable), or a 2-D array with
`variables=[...]`. The graph-level verifiers are linear-Gaussian. They remained
accurate under heavy-tailed (Laplace) errors in the robustness experiments.

**Candidate formats.** Any mix of the following:

| format | example |
|---|---|
| edge-list string | `"Z -> T\nZ -> Y\nT -> Y"` (also `→`, `=>`; chains `A -> B -> C`) |
| name pairs | `[("Z", "T"), ("T", "Y")]` |
| parent mapping | `{"T": ["Z"], "Y": ["Z", "T"]}` |
| adjacency matrix | `A[i, j] = 1` for `i -> j`, in column order |
| networkx | `nx.DiGraph([...])` (install the `graphs` extra) |
| proposer | any object with `propose(variables, data)` |

**Result.** `AgentResult` exposes:

* `estimate`, `std_error`, `interval`;
* `decision` (+1 / −1 / 0) and `decision_label`;
* `verified`, `n_verified`, `plans`;
* `stats`: the numbers of verifications, candidate edits and repaired plans.

Each `PlanOutcome` has `checks`, `initial_checks`, `edits`, `estimate`, `std_error`,
`adjustment_set`, `null_effect_claim` and `final_graph`.

## 2. Proposers

```python
from causalagent import (EnsembleProposer, LLMGraphProposer, NoisyExpertProposer,
                         PCProposer, StaticProposer)

llm = LLMGraphProposer(llm=my_llm, descriptions={...}, domain="epidemiology", n_samples=5)
experts = StaticProposer([graph_a, graph_b], names=["cardiologist", "epidemiologist"])
pool = EnsembleProposer(llm, experts, PCProposer(alpha=0.01), majority_of=[0, 1])
result = CausalAgent().run(df, pool, "T", "Y")
```

* `LLMGraphProposer` calls `my_llm(prompt)` (or `my_llm(prompt, sample_index)`) once per
  sample. It parses arrow lists, numbered or bulleted lists and JSON edge lists, matches
  names case-insensitively and drops edges that would close a cycle. It keeps
  `responses_` and per-sample `diagnostics_` (unknown names, dropped edges). The prompt
  template is configurable (`prompt_template`, `build_prompt`).
* `EnsembleProposer` concatenates proposers and inserts the majority graph of the
  proposers listed in `majority_of`, which gives the pool of the graph benchmark.
* `NoisyExpertProposer(reference, rho, n_proposals, seed)` perturbs a reference graph
  (missing, reversed and spurious edges at rate `rho`), which is useful for stress tests.
* Write your own: any class with `propose(variables, data) -> list[graph]`; optionally
  set `self.names_` to label the candidates.

## 3. Covariate-set plans with `TabularCausalAgent`

```python
from causalagent import AdjustmentPlan, TabularCausalAgent

agent = TabularCausalAgent(estimand="ATT", alpha=0.05, ict=True, negative_controls=True,
                           agreement=True, overlap=True, repair=True,
                           trim_ladder=(0.02, 0.05, 0.10))
result = agent.run(df, "treat", "re78",
                   plans=[AdjustmentPlan(["age", "educ"], "Reg", "demographics"), ...],
                   reference_covariates=all_pre_treatment,          # ICT reference / augmentation pool
                   negative_controls={"re75": ["re75", "u75"]},     # pseudo-outcome -> columns to drop
                   threshold=0.0)
```

The treatment must be binary (0/1). The estimators are:

* ATE: `OLS`, `IPW`, `AIPW`, `DML`, `T-learner`;
* ATT: `Reg`, `IPW`, `AIPW`, `Match`.

Plans can also be given as dicts, e.g. `{"covariates": [...], "estimator": "AIPW"}`.
`PlanOutcome.info` records the final estimator and the number of trimmed units.

## 4. Custom checks and background knowledge

```python
from causalagent import CausalAgent, CheckResult, forbidden_edge_check, required_edge_check

def no_long_adjustment_sets(ctx):
    O = (ctx.adjustment_sets or {}).get("O", [])
    return CheckResult("small-O", 1.0 if len(O) <= 10 else 0.0)

agent = CausalAgent(checks=[forbidden_edge_check("Y", "T"),
                            required_edge_check("Z", "T"),
                            no_long_adjustment_sets])
```

`ctx` is a `CheckContext` that exposes:

* `data` (the cached covariance via `ctx.data.S`);
* `adjacency`, `treatment`, `outcome`;
* `adjustment_sets` (`None` for a null-effect claim);
* `variables`, and `index(name)`.

A plan passes only if every custom check exceeds `alpha`, and custom p-values also
enter the certificate score.

## 5. Command line

```bash
causalagent graph --data obs.csv --treatment T --outcome Y --candidate a.txt --candidate b.txt \
    [--alpha 0.05] [--threshold 0] [--mode core|ancestral|global] [--no-repair] [--json out.json]
causalagent tabular --data d.csv --treatment t --outcome y --plans plans.json \
    [--estimand ATE|ATT] [--negative-control PSEUDO=COL1,COL2] [--json out.json]
causalagent benchmark --network ecoli70 --seeds 2 [--n 2000 --rho 0.3 --K 5] [--csv out.csv]
```

`plans.json` is either a list of plans or
`{"plans": [...], "reference_covariates": [...]}`.

## 6. Benchmarks

```python
from causalagent.benchmarks import GraphBenchmark, standard_methods, summarize

def my_method(inst, T, Y):
    # inst.data (Data), inst.X, inst.proposals, inst.pool, inst.true_graph, inst.total_effects
    ...
    return estimate, std_error, decision

methods = standard_methods() | {"mine": my_method}
df = GraphBenchmark("arth150", n=2000, rho=0.3, K=5).evaluate(methods, seeds=range(5))
print(summarize(df))      # mRAE, success, sign, coverage, harm, selective risk, interval coverage
```

The networks are `ecoli70`, `magic-niab`, `magic-irri` and `arth150`.
`GraphBenchmark` accepts `noise="laplace"` and `hide_frac` (latent variables), and also
any custom `LinearGaussianNetwork`.

## 7. Data and caching

`causalagent.datasets` downloads data from the original sources on first use and caches
it under `$CAUSALAGENT_DATA` (default `~/.causalagent_data`):

* `load_lgbn(name)` builds the bnlearn network with pgmpy;
* `load_ihdp(i)` loads IHDP replications 1–100;
* `load_lalonde("CPS" | "PSID" | "NSW")` returns a DataFrame and the experimental
  benchmark.

## 8. Choosing settings

* **Verifier mode.** Use `core` by default and `global` when candidates may omit
  variables entirely; `global` is slower on large graphs.
* **α.** Results in the sensitivity experiments were stable for α ∈ {0.01, 0.05, 0.10}.
* **Number of proposals.** More proposals sharpen the orientation prior; the error
  dropped from 0.451 (K = 1) to 0.106 (K = 5) in the sensitivity study.
* **Interpretation.** An abstention (`decision == 0`) means the verified evidence does not
  support a decision at the requested confidence level.
