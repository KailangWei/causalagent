"""Command-line interface.

Examples::

    # graph plans: one edge-list file ("A -> B" per line) per candidate graph
    causalagent graph --data obs.csv --treatment T --outcome Y --candidate g1.txt --candidate g2.txt

    # covariate-adjustment plans described in a JSON file
    causalagent tabular --data jobs.csv --treatment treat --outcome re78 --estimand ATT \\
        --plans plans.json --negative-control re75=re75,u75,re75sq

    # graph benchmark on one network (downloads the network on first use)
    causalagent benchmark --network ecoli70 --seeds 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["main"]


def _read_table(path: str):
    import pandas as pd

    return pd.read_csv(path, sep=None, engine="python")


def _emit(result, args) -> None:
    print(result.summary())
    if args.json:
        Path(args.json).write_text(result.to_json(indent=2))
        print(f"\nfull report written to {args.json}")


def _cmd_graph(args) -> int:
    from .agents.graph import CausalAgent

    df = _read_table(args.data)
    cands = [Path(f).read_text() for f in args.candidate]
    agent = CausalAgent(alpha=args.alpha, verifier_mode=args.mode, repair=not args.no_repair)
    res = agent.run(
        df,
        cands,
        args.treatment,
        args.outcome,
        threshold=args.threshold,
        candidate_names=[Path(f).stem for f in args.candidate],
    )
    _emit(res, args)
    return 0


def _cmd_tabular(args) -> int:
    from .agents.tabular import AdjustmentPlan, TabularCausalAgent

    df = _read_table(args.data)
    spec = json.loads(Path(args.plans).read_text())
    plans = [AdjustmentPlan(**p) for p in (spec["plans"] if isinstance(spec, dict) else spec)]
    ref = spec.get("reference_covariates") if isinstance(spec, dict) else None
    ncs = {}
    for item in args.negative_control or []:
        col, _, excl = item.partition("=")
        ncs[col] = [c for c in excl.split(",") if c] or [col]
    agent = TabularCausalAgent(estimand=args.estimand, alpha=args.alpha, repair=not args.no_repair)
    res = agent.run(
        df,
        args.treatment,
        args.outcome,
        plans,
        reference_covariates=ref,
        negative_controls=ncs or None,
        threshold=args.threshold,
    )
    _emit(res, args)
    return 0


def _cmd_benchmark(args) -> int:
    from .benchmarks import GraphBenchmark, standard_methods, summarize

    bench = GraphBenchmark(args.network, n=args.n, rho=args.rho, K=args.K)
    df = bench.evaluate(standard_methods(args.alpha), seeds=range(args.seeds))
    print(summarize(df).round(3).to_string())
    if args.csv:
        df.to_csv(args.csv, index=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="causalagent", description="Verification-driven causal inference.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--alpha", type=float, default=0.05, help="level of every check")
    common.add_argument("--threshold", type=float, default=0.0, help="decision threshold c")
    common.add_argument("--json", help="write the full audit report to this JSON file")
    common.add_argument("--no-repair", action="store_true", help="disable the repair loop")

    g = sub.add_parser("graph", parents=[common], help="estimate an effect from candidate graphs")
    g.add_argument("--data", required=True, help="CSV/TSV file with one column per variable")
    g.add_argument("--treatment", required=True)
    g.add_argument("--outcome", required=True)
    g.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="edge-list file ('A -> B' per line); repeat for several candidates",
    )
    g.add_argument("--mode", default="core", choices=["core", "ancestral", "global"])
    g.set_defaults(func=_cmd_graph)

    t = sub.add_parser("tabular", parents=[common], help="estimate ATE/ATT from adjustment plans")
    t.add_argument("--data", required=True)
    t.add_argument("--treatment", required=True)
    t.add_argument("--outcome", required=True)
    t.add_argument(
        "--plans",
        required=True,
        help='JSON: [{"covariates": [...], "estimator": "AIPW", "name": "..."}] or '
        '{"plans": [...], "reference_covariates": [...]}',
    )
    t.add_argument("--estimand", default="ATE", choices=["ATE", "ATT"])
    t.add_argument(
        "--negative-control",
        action="append",
        help="PSEUDO_OUTCOME=COL1,COL2 (columns removed before testing); repeatable",
    )
    t.set_defaults(func=_cmd_tabular)

    b = sub.add_parser("benchmark", help="run the graph benchmark on one network")
    b.add_argument("--network", default="ecoli70")
    b.add_argument("--seeds", type=int, default=1)
    b.add_argument("--n", type=int, default=2000)
    b.add_argument("--rho", type=float, default=0.3)
    b.add_argument("--K", type=int, default=5)
    b.add_argument("--alpha", type=float, default=0.05)
    b.add_argument("--csv", help="write per-query results to this CSV file")
    b.set_defaults(func=_cmd_benchmark)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
