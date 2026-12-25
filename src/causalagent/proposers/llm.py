"""Use a large language model as a graph proposer.

The proposer is client-agnostic: pass any callable ``llm(prompt) -> str`` (a
wrapper around your provider's SDK, a local model, or a cached response store).
Each call yields one candidate graph; sampling several responses gives the
proposal ensemble that CausalAgent verifies, repairs and aggregates.

Example::

    def llm(prompt: str) -> str:
        return my_client.generate(prompt)          # any text-generation backend

    proposer = LLMGraphProposer(llm, descriptions={"smoking": "cigarettes per day", ...},
                                domain="epidemiology", n_samples=5)
    result = CausalAgent().run(df, proposer, treatment="smoking", outcome="cancer")
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ..graphs import creates_cycle, parse_edge_list

__all__ = ["LLMGraphProposer", "DEFAULT_PROMPT", "parse_llm_edges", "edges_to_dag"]

DEFAULT_PROMPT = """You are an expert in {domain}.
{context}
Consider the following variables:
{variable_block}

List every direct causal relationship among these variables, one per line, in the form
CAUSE -> EFFECT
using the variable names exactly as written above. Do not list indirect effects or cycles.
Answer with the list of edges only."""


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", str(s).strip().strip("`*'\"").lower())


def parse_llm_edges(text: str, variables: Sequence[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """Extract ``(cause, effect)`` pairs from an LLM response.

    Accepts arrow lists (``A -> B``, ``A → B``, bullets and numbering allowed) and
    JSON (``{"edges": [["A", "B"], ...]}``, ``[{"cause": "A", "effect": "B"}]`` or
    ``[["A", "B"]]``).  Names are matched case-insensitively, ignoring spaces,
    underscores and dashes.  Returns the matched edges and the unmatched names.
    """
    lookup = {_norm(v): v for v in variables}
    raw: list[tuple[str, str]] = []
    obj: Any = None
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            obj = None
    if obj is not None:
        items = obj.get("edges", []) if isinstance(obj, dict) else obj
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict):
                u = it.get("cause", it.get("source", it.get("from")))
                v = it.get("effect", it.get("target", it.get("to")))
                if u is not None and v is not None:
                    raw.append((str(u), str(v)))
            elif isinstance(it, (list, tuple)) and len(it) == 2:
                raw.append((str(it[0]), str(it[1])))
    if not raw:
        cleaned = "\n".join(re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln) for ln in text.splitlines())
        raw = parse_edge_list(cleaned)
    edges, unknown = [], []
    for u, v in raw:
        nu, nv = lookup.get(_norm(u)), lookup.get(_norm(v))
        if nu is None or nv is None:
            unknown += [x for x, n in ((u, nu), (v, nv)) if n is None]
            continue
        if nu != nv and (nu, nv) not in edges:
            edges.append((nu, nv))
    return edges, unknown


def edges_to_dag(edges: Sequence[tuple[str, str]], variables: Sequence[str]) -> tuple[np.ndarray, list]:
    """Build an adjacency matrix, skipping (and reporting) edges that would close a cycle."""
    index = {v: i for i, v in enumerate(variables)}
    A = np.zeros((len(variables), len(variables)), int)
    dropped = []
    for u, v in edges:
        i, j = index[u], index[v]
        if A[j, i] or creates_cycle(A, i, j):
            dropped.append((u, v))
            continue
        A[i, j] = 1
    return A, dropped


class LLMGraphProposer:
    """Sample candidate DAGs from a language model.

    Parameters
    ----------
    llm
        Callable mapping a prompt to the model's text response.  If it accepts a
        second argument, it receives the sample index (useful for seeding).
    descriptions
        Optional variable descriptions shown in the prompt.
    n_samples
        Number of responses (= candidate graphs) to draw.
    domain, context
        Free text inserted into the prompt.
    prompt_template
        Template with ``{domain}``, ``{context}`` and ``{variable_block}`` fields.
    """

    def __init__(
        self,
        llm: Callable[..., str],
        descriptions: Mapping[str, str] | None = None,
        n_samples: int = 5,
        domain: str = "the application domain",
        context: str = "",
        prompt_template: str = DEFAULT_PROMPT,
    ):
        self.llm = llm
        self.descriptions = dict(descriptions or {})
        self.n_samples = n_samples
        self.domain = domain
        self.context = context
        self.prompt_template = prompt_template
        self.responses_: list[str] = []
        self.diagnostics_: list[dict[str, Any]] = []

    def build_prompt(self, variables: Sequence[str]) -> str:
        lines = [f"- {v}: {self.descriptions[v]}" if v in self.descriptions else f"- {v}" for v in variables]
        return self.prompt_template.format(
            domain=self.domain, context=self.context, variable_block="\n".join(lines)
        )

    def _call(self, prompt: str, k: int) -> str:
        try:
            return str(self.llm(prompt, k))
        except TypeError:
            return str(self.llm(prompt))

    def propose(self, variables: Sequence[str], data: Any = None) -> list[np.ndarray]:
        variables = [str(v) for v in variables]
        prompt = self.build_prompt(variables)
        graphs, self.responses_, self.diagnostics_ = [], [], []
        for k in range(self.n_samples):
            text = self._call(prompt, k)
            edges, unknown = parse_llm_edges(text, variables)
            A, dropped = edges_to_dag(edges, variables)
            graphs.append(A)
            self.responses_.append(text)
            self.diagnostics_.append(
                dict(n_edges=int(A.sum()), unknown_names=unknown, dropped_for_cycles=dropped)
            )
        self.names_ = [f"llm-{k + 1}" for k in range(self.n_samples)]
        return graphs
