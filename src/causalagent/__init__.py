"""CausalAgent: verification-driven causal inference and decision-making.

Candidate causal analysis plans -- graphs from LLMs, experts or discovery
algorithms, or covariate sets with estimators -- must earn typed, data-grounded
certificates before they may influence an estimate or a decision:

* **L1 structural**: query-targeted local Markov tests (exact F tests + Simes);
* **L2 identification**: the identification-consistency test (ICT) and
  negative-control outcomes;
* **L3 estimation**: doubly robust agreement and overlap checks.

Failing plans are repaired by verifier-proposed edits under a penalised
likelihood with a proposal-ensemble prior; verified plans are aggregated into a
consensus with dispersion-inflated uncertainty, and decisions are issued only
when that interval excludes the decision threshold.

Quick start::

    from causalagent import CausalAgent
    result = CausalAgent().run(df, ["Z -> T\\nZ -> Y\\nT -> Y", "T -> Y"], "T", "Y")
    print(result.summary())
"""

from ._version import __version__
from .agents.graph import CausalAgent, GraphEngine
from .agents.tabular import AdjustmentPlan, TabularCausalAgent, TabularEngine
from .graphs import parse_edge_list, to_adjacency
from .proposers import (
    EnsembleProposer,
    LLMGraphProposer,
    NoisyExpertProposer,
    PCProposer,
    StaticProposer,
    majority_graph,
)
from .results import AgentResult, CheckResult, Edit, PlanOutcome
from .stats import Data
from .verify import CheckContext, forbidden_edge_check, required_edge_check

__all__ = [
    "__version__",
    "CausalAgent",
    "GraphEngine",
    "TabularCausalAgent",
    "TabularEngine",
    "AdjustmentPlan",
    "AgentResult",
    "PlanOutcome",
    "CheckResult",
    "Edit",
    "CheckContext",
    "forbidden_edge_check",
    "required_edge_check",
    "StaticProposer",
    "EnsembleProposer",
    "NoisyExpertProposer",
    "LLMGraphProposer",
    "PCProposer",
    "majority_graph",
    "Data",
    "to_adjacency",
    "parse_edge_list",
]
