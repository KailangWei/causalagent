# Concepts

This page describes how CausalAgent turns imperfect proposals into a verified estimate
and a decision.

## Plans, certificates and decisions

A causal query is `(T, Y, θ, c)`: the effect `θ` of an intervention on `T` on the
outcome `Y`, together with a decision threshold `c` ("act if θ > c").

A **plan** is an executable object `π = (G, Z, m)`, where:

* `G` is a candidate DAG (possibly absent when a covariate set is proposed directly);
* `Z` is an adjustment set (implied by `G` or proposed directly);
* `m` is an estimator.

A **proposer** outputs a pool of plans. CausalAgent treats proposers as black boxes and
assumes only that they can be wrong. LLM samples, experts, discovery algorithms and
covariate selectors are all valid proposers.

A **certificate** is the vector of p-values of the plan's typed checks. A plan is
*verified* when every check exceeds the level `α`. The agent returns an estimate, an
uncertainty and a decision `δ ∈ {+1, −1, 0}`, where `0` means *abstain*.

## L1: query-targeted structural verification

Let `R = An_G({T, Y})` be the ancestral closure of the query in the candidate graph.
The **identification core** is

```
K = {T, Y} ∪ pa(T) ∪ pa(Y) ∪ O(T, Y) ∪ cn(T, Y)
```

Here `O` is the optimal adjustment set (Henckel et al. 2022) and `cn` are the causal
nodes (Perković et al. 2018). For every `j ∈ K`, an exact F test checks the local Markov
condition `X_j ⫫ nd_R(j) \ pa(j) | pa(j)`. The node-wise p-values are combined with
Simes' procedure. Besides the p-value, each test reports the t statistics of the tested
non-descendants, which tell the repair operator where a violation sits.

`LocalMarkovVerifier(mode=...)` offers three modes:

| mode | tested nodes | use when |
|---|---|---|
| `core` (default) | identification core `K` | candidates span the variables; fastest |
| `ancestral` | all of `R` | extra structural scrutiny near the query |
| `global` | every node | candidates may leave relevant variables disconnected |

## L2: identification-consistency test (ICT)

A correct graph implies several valid adjustment sets: the parents of `T`, the
ancestors of `T`, the canonical set and the optimal set. All of them identify the same
effect; they are *confounding-equivalent* (Pearl and Paz 2014). ICT estimates the
effect with each distinct set, stacks the influence functions of the estimators and
tests equality of all estimates with a generalised Wald statistic (χ² with the rank of
the contrast covariance). A graph that claims a null effect is tested through the
implied independence `Y ⫫ T | pa(T)`.

For **covariate-set plans**, the reference is the maximal pre-treatment set. A valid
set must be confounding-equivalent to it, which ICT tests with paired, cross-fitted
AIPW estimators. **Negative-control outcomes** (a pre-treatment variable used as a
pseudo-outcome) give an additional identification check: a significant "effect" on a
pseudo-outcome falsifies the design.

## L3: estimation checks (covariate-set plans)

* **Agreement**: a non-doubly-robust estimator (regression, IPW, matching, T-learner)
  is compared with AIPW on the same adjustment set, using paired influence functions.
* **Overlap**: the check flags plans with more than 10% of the units (ATE) or treated
  units (ATT) outside `[0.025, 0.975]` in estimated propensity.

## Verification-guided repair

**Graph plans.** For each of the five most strongly violated core nodes `j`, the
non-descendant `w` with the largest |t| proposes the edits `w → j` and `j → w`. Edges
incident to `T` or `Y` may also be deleted or reversed. An edit `G → G'` is accepted
only if it lowers

```
J = ½ Σ_{changed families} ΔBIC  −  λ Σ_{changed pairs} Δ log ϖ
```

where `ϖ` is a Dirichlet-smoothed edge-state prior estimated from the proposal ensemble
(the probabilities of `a → b`, `b → a` and no edge). The BIC term stops the loop from
passing verification by deleting testable implications. Markov-equivalent edits leave
the likelihood unchanged, so the prior decides them. In effect the data determine which
edges exist and the proposals determine the directions the data cannot identify. Up to
`max_repair_steps` greedy edits are made per plan.

**Covariate-set plans.** A failed identification check augments `Z` with the omitted
pre-treatment covariates ranked by confounding relevance. If identification still fails
for an ATT plan, comparison units with low propensity are trimmed (0.02, 0.05, 0.10);
all treated units are kept, so the ATT estimand is unchanged. A failed agreement check
switches the estimator to AIPW.

## Verified consensus and the selective decision rule

The verified plans `V` are aggregated by

```
τ̂ = median{τ̂(π) : π ∈ V}
ŝ² = median{ŝ²(π) : π ∈ V} + (1.4826 · MAD{τ̂(π) : π ∈ V})²
```

The median protects the consensus against a minority of verified but wrong plans, such
as plans that differ only in Markov-equivalent orientations, which no observational
test can detect. The MAD term widens the interval when verified plans disagree. The
decision is `sign(τ̂ − c)` when `|τ̂ − c| > z ŝ` and abstention otherwise, or when no plan
is verified.

## Audit trail

Every `PlanOutcome` records:

* its initial and final checks;
* the edits applied (`Edit(kind, source, target)`);
* its estimate and standard error;
* its adjustment set and whether it claims a null effect.

`AgentResult.summary()` prints a report and `AgentResult.to_json()` serialises
everything, including the repaired adjacency matrices.

## References

* Pearl J, Paz A (2014). Confounding equivalence in causal inference. *J. Causal Inference* 2(1):75–93.
* Perković E, Textor J, Kalisch M, Maathuis MH (2018). Complete graphical characterization and
  construction of adjustment sets in Markov equivalence classes of ancestral graphs. *JMLR* 18(220):1–62.
* Henckel L, Perković E, Maathuis MH (2022). Graphical criteria for efficient total effect estimation via
  adjustment in causal linear models. *JRSS-B* 84(2):579–599.
* Simes RJ (1986). An improved Bonferroni procedure for multiple tests of significance. *Biometrika* 73(3):751–754.
* Robins JM, Rotnitzky A, Zhao LP (1994). Estimation of regression coefficients when some regressors are not
  always observed. *JASA* 89(427):846–866.
* Chernozhukov V et al. (2018). Double/debiased machine learning for treatment and structural parameters.
  *Econometrics Journal* 21(1):C1–C68.
* Crump RK, Hotz VJ, Imbens GW, Mitnik OA (2009). Dealing with limited overlap in estimation of average
  treatment effects. *Biometrika* 96(1):187–199.
