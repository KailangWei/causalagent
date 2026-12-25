"""Repair strategies (PC-SEM-Refine, VGMA-Repair) and CausalAgent on the graph benchmark.
Data, queries and proposal pools are built exactly as in exp_graph.py (same seeds), so
the two result files can be combined query by query."""
import argparse
import os
import time

import numpy as np
import pandas as pd

from causalagent.adjustment import adjustment_sets
from causalagent.agents.graph import GraphEngine as GraphCausalAgent
from causalagent.baselines.pcsem import median_mad_consensus, pc_sem_query, pc_sem_refine_graphs
from causalagent.baselines.vgma import VGMARepair
from causalagent.benchmarks import select_queries
from causalagent.datasets import load_lgbn
from causalagent.lsem import sample_lsem
from causalagent.proposers import dag_extension, majority_graph, perturb_graph, run_pc
from causalagent.stats import Data, ols_effect


def build(net, seed, n, rho, K, Q, noise, hide_frac):
    net_obj = load_lgbn(net)
    B, sd = net_obj.B, net_obj.sd
    Atrue = (B != 0).astype(int)
    queries, TE, sdev = select_queries(B, sd, Q)
    rng = np.random.default_rng(1000 + seed)
    X = sample_lsem(B, sd, n, rng, noise=noise)
    p_all = B.shape[0]
    cands = [perturb_graph(Atrue, rho, rng) for _ in range(K)]
    if hide_frac > 0:
        qn = set([a for q in queries for a in q])
        pool_h = [v for v in range(p_all) if v not in qn]
        H = set(rng.choice(pool_h, int(round(hide_frac * p_all)), replace=False).tolist())
        obs = [v for v in range(p_all) if v not in H]
        mp = {v: i for i, v in enumerate(obs)}
        X = X[:, obs]
        Atrue = Atrue[np.ix_(obs, obs)]
        cands = [c[np.ix_(obs, obs)] for c in cands]
        TE = TE[np.ix_(obs, obs)]
        queries = [(mp[a], mp[b]) for a, b in queries]
    dr, un = run_pc(X)
    Apc = dag_extension(dr, un)
    Amaj = majority_graph(cands)
    pool = cands + [Amaj, Apc]
    return X, Atrue, TE, queries, cands, pool


def split_agent(X, cands, pool, T, Y, alpha):
    h = X.shape[0] // 2
    D1, D2 = Data(X[:h]), Data(X[h:])
    ag = GraphCausalAgent(D1, alpha_lmc=alpha, alpha_ict=alpha, prior_graphs=cands)
    out = ag.run(pool, T, Y)
    ests = []
    for pl in out['plans']:
        if pl['cert']['passed']:
            sets = adjustment_sets(pl['A'], T, Y)
            if sets is None:
                ests.append((0.0, 0.0))
            else:
                t, _, se = ols_effect(D2, T, Y, sets['O'])
                ests.append((t, se))
    if not ests:
        best = max(out['plans'], key=lambda pl: pl['cert']['score'])
        sets = adjustment_sets(best['A'], T, Y)
        t = 0.0 if sets is None else ols_effect(D2, T, Y, sets['O'])[0]
        return t, np.inf, 0, 0
    tau, s, dec = median_mad_consensus([e[0] for e in ests], [e[1] for e in ests])
    return tau, s, dec, len(ests)


PCSEM_GRID = {'PC-SEM-Refine (alpha=0.01)': (0.01, 3), 'PC-SEM-Refine (alpha=0.10)': (0.10, 3),
              'PC-SEM-Refine (k=2)': (0.05, 2), 'PC-SEM-Refine (k=4)': (0.05, 4)}


def run_one(net, seed, n, rho, K, Q, noise='gauss', alpha=0.05, hide_frac=0.0,
            budgets=(25,), with_split=True, pcsem_grid=False):
    X, Atrue, TE, queries, cands, pool = build(net, seed, n, rho, K, Q, noise, hide_frac)
    D = Data(X)
    t0 = time.time()
    refined, ntests = pc_sem_refine_graphs(D, pool, alpha=alpha, max_k=3)
    t_ref = time.time() - t0
    audit = GraphCausalAgent(D, alpha_lmc=alpha, alpha_ict=alpha, repair=False)
    grid = {}
    if pcsem_grid:
        for name, (a_, k_) in PCSEM_GRID.items():
            grid[name] = pc_sem_refine_graphs(D, pool, alpha=a_, max_k=k_)[0]
    rows = []
    for (T, Y) in queries:
        tau = TE[T, Y]
        res = {}
        # CausalAgent (instrumented)
        ag = GraphCausalAgent(D, alpha_lmc=alpha, alpha_ict=alpha, prior_graphs=cands)
        t1 = time.time()
        out = ag.run(pool, T, Y)
        res['CausalAgent'] = dict(est=out['tau'], se=out['se_agg'], dec=out['decision'],
                                  n_verified=out['n_verified'], n_verifications=ag.n_verifications,
                                  n_cand=ag.n_cand + ag.n_verifications, n_edits=out['n_edits'],
                                  n_init_fail=out['n_init_fail'], n_repaired=out['n_repaired'],
                                  runtime=time.time() - t1)
        # PC-SEM-Refine (refinement cost amortised over the queries of this run)
        t1 = time.time()
        r = pc_sem_query(D, refined, T, Y)
        c0 = [audit.verify(A, T, Y)['passed'] for A in pool]
        c1 = [audit.verify(A, T, Y)['passed'] for A in refined]
        nfail = sum(not c for c in c0)
        res['PC-SEM-Refine'] = dict(est=r['tau'], se=r['se_agg'], dec=r['decision'],
                                    n_verified=sum(c1), n_verifications=0,
                                    n_cand=ntests / len(queries), n_edits=np.nan,
                                    n_init_fail=nfail,
                                    n_repaired=sum((not a) and b for a, b in zip(c0, c1)),
                                    runtime=t_ref / len(queries) + (time.time() - t1) * 0.0)
        # VGMA-Repair under verification budgets
        for Bud in budgets:
            vg = VGMARepair(D, alpha=alpha, budget=Bud)
            t1 = time.time()
            o = vg.run(pool, T, Y)
            name = 'VGMA-Repair' if Bud == 25 else f'VGMA-Repair (B={Bud})'
            res[name] = dict(est=o['tau'], se=o['se_agg'], dec=o['decision'],
                             n_verified=o['n_verified'], n_verifications=o['n_calls'],
                             n_cand=o['n_calls'], n_edits=o['n_edits'],
                             n_init_fail=o['n_init_fail'], n_repaired=o['n_repaired'],
                             runtime=time.time() - t1)
        for name, rg in grid.items():
            r = pc_sem_query(D, rg, T, Y)
            res[name] = dict(est=r['tau'], se=r['se_agg'], dec=r['decision'], n_verified=np.nan,
                             n_verifications=np.nan, n_cand=np.nan, n_edits=np.nan,
                             n_init_fail=np.nan, n_repaired=np.nan, runtime=np.nan)
        if with_split:
            t1 = time.time()
            ts, ss, ds, nv = split_agent(X, cands, pool, T, Y, alpha)
            res['CA sample-split'] = dict(est=ts, se=ss, dec=ds, n_verified=nv,
                                          n_verifications=np.nan, n_cand=np.nan, n_edits=np.nan,
                                          n_init_fail=np.nan, n_repaired=np.nan,
                                          runtime=time.time() - t1)
        for m, v in res.items():
            dec = v['dec']
            rows.append(dict(net=net, seed=seed, n=n, rho=rho, K=K, noise=noise, T=T, Y=Y,
                             tau=tau, method=m, est=v['est'], se=v['se'], dec=dec,
                             rae=abs(v['est'] - tau) / abs(tau),
                             sign_ok=int(np.sign(v['est']) == np.sign(tau)),
                             dec_ok=int(dec == np.sign(tau)) if dec != 0 else np.nan,
                             n_verified=v['n_verified'], n_verifications=v['n_verifications'],
                             runtime=v['runtime'], n_cand=v['n_cand'], n_edits=v['n_edits'],
                             n_init_fail=v['n_init_fail'], n_repaired=v['n_repaired'],
                             n_pool=len(pool), hide=hide_frac))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nets', default='ecoli70,magic-niab,magic-irri,arth150')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--rho', type=float, default=0.3)
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--Q', type=int, default=10)
    ap.add_argument('--noise', default='gauss')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--hide', type=float, default=0.0)
    ap.add_argument('--budgets', default='25')
    ap.add_argument('--no_split', action='store_true')
    ap.add_argument('--pcsem_grid', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)
    budgets = tuple(int(b) for b in args.budgets.split(','))
    rows = []
    for net in args.nets.split(','):
        for seed in range(args.seeds):
            t0 = time.time()
            rows += run_one(net, seed, args.n, args.rho, args.K, args.Q, noise=args.noise,
                            alpha=args.alpha, hide_frac=args.hide, budgets=budgets,
                            with_split=not args.no_split, pcsem_grid=args.pcsem_grid)
            print(net, seed, f'{time.time() - t0:.1f}s', flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    df = pd.DataFrame(rows)
    g = df.groupby('method').agg(mRAE=('rae', lambda x: np.mean(np.minimum(x, 2))),
                                 sign=('sign_ok', 'mean'), cov=('dec', lambda x: np.mean(x != 0)),
                                 nver=('n_verified', 'mean'), calls=('n_verifications', 'mean'),
                                 t=('runtime', 'mean'))
    print(g.sort_values('mRAE').to_string())
