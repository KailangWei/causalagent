# Changelog

## 0.1.0 (2026-12-25)

First public release.

* `CausalAgent` for graph plans: L1 query-targeted local Markov verification,
  L2 identification-consistency test, verification-guided repair with a penalised
  likelihood and a proposal-ensemble prior, verified consensus, selective decisions.
* `TabularCausalAgent` for covariate-set plans: ICT with doubly robust estimators,
  negative-control outcomes, estimator agreement, overlap, augmentation/trimming/AIPW
  repairs; ATE and ATT estimators with influence functions.
* Proposers: `LLMGraphProposer`, `PCProposer`, `NoisyExpertProposer`, `StaticProposer`,
  `EnsembleProposer`.
* Custom checks (`CheckContext`, `forbidden_edge_check`, `required_edge_check`).
* Typed, serialisable results with a full audit trail.
* Baselines: selection, refuters, permutation falsification, PC-IDA, PC-SEM-Refine,
  VGMA-Repair.
* Benchmark harness for the bnlearn networks; loaders for IHDP and LaLonde.
* Command-line interface `causalagent graph | tabular | benchmark`.
* Experiment scripts with reference results.
