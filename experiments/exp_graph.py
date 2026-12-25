"""Graph benchmark: causal effect estimation with imperfect graph proposals on four
linear-Gaussian Bayesian networks from the bnlearn repository (ecoli70, magic-niab,
magic-irri, arth150), with selection, discovery and refutation baselines and ablations."""
import argparse
import os
import time

import numpy as np
import pandas as pd

from causalagent.agents.graph import GraphEngine as GraphCausalAgent
from causalagent.baselines import bic_score, global_falsify_pvalue, local_ida, oset_estimate, refuter_pass
from causalagent.benchmarks import select_queries
from causalagent.datasets import load_lgbn
from causalagent.graphs import shd
from causalagent.lsem import sample_lsem
from causalagent.proposers import dag_extension, majority_graph, perturb_graph, run_pc
from causalagent.stats import Data, ols_effect

AGENT_VARIANTS = {
    'CausalAgent': dict(),
    'CA w/o L1 (LMC)': dict(use_lmc=False),
    'CA w/o L2 (ICT)': dict(use_ict=False),
    'CA w/o repair': dict(repair=False),
    'CA w/o prior': dict(no_prior=True),
    'CA global-LMC': dict(lmc_mode='global'),
    'CA ancestral-LMC': dict(lmc_mode='ancestral'),
    'CA top-1': dict(aggregate='top1'),
    'CA mean-agg': dict(aggregate='mean'),
}


def run_one(net, seed, n, rho, K, Q, noise='gauss', variants=None, alpha=0.05,
            hide_frac=0.0, run_global=True):
    net_obj = load_lgbn(net)
    B, sd = net_obj.B, net_obj.sd
    Atrue = (B != 0).astype(int)
    queries, TE, sdev = select_queries(B, sd, Q)
    rng = np.random.default_rng(1000 + seed)
    X = sample_lsem(B, sd, n, rng, noise=noise)
    p_all = B.shape[0]
    sd_all = X.std(0)
    cands = [perturb_graph(Atrue, rho, rng) for _ in range(K)]
    if hide_frac > 0:
        # latent variables: hide a random subset of non-query nodes from the data and
        # from every proposal (graphs are drawn over observed variables only)
        qn = set([a for q in queries for a in q])
        pool_h = [v for v in range(p_all) if v not in qn]
        H = set(rng.choice(pool_h, int(round(hide_frac * p_all)), replace=False).tolist())
        obs = [v for v in range(p_all) if v not in H]
        mp = {v: i for i, v in enumerate(obs)}
        X = X[:, obs]
        Atrue = Atrue[np.ix_(obs, obs)]
        cands = [c[np.ix_(obs, obs)] for c in cands]
        TE = TE[np.ix_(obs, obs)]
        sd_all = sd_all[obs]
        queries = [(mp[a], mp[b]) for a, b in queries]
    D = Data(X)
    t0 = time.time()
    dr, un = run_pc(X)
    Apc = dag_extension(dr, un)
    t_pc = time.time() - t0
    Amaj = majority_graph(cands)
    pool = cands + [Amaj, Apc]
    bic = [bic_score(D, A) for A in pool]
    i_bic = int(np.argmin(bic))
    if run_global:
        gf = [global_falsify_pvalue(D, A, np.random.default_rng(seed), n_perm=30, alpha=alpha)
              for A in pool]
        i_gf = int(min(range(len(pool)), key=lambda k: (gf[k][0], gf[k][1])))
    rows = []
    variants = variants if variants is not None else AGENT_VARIANTS
    for (T, Y) in queries:
        tau = TE[T, Y]
        res = {}
        se_un = ols_effect(D, T, Y, [])
        res['Unadjusted'] = (se_un[0], se_un[2])
        res['Direct'] = oset_estimate(D, cands[0], T, Y)
        res['Self-Consistency'] = oset_estimate(D, Amaj, T, Y)
        ida, ida_all = local_ida(D, dr, un, T, Y)
        res['PC-IDA'] = (ida, np.nan)
        res['PC-DAG'] = oset_estimate(D, Apc, T, Y)
        res['BIC-Select'] = oset_estimate(D, pool[i_bic], T, Y)
        if run_global:
            res['Global-Falsify'] = oset_estimate(D, pool[i_gf], T, Y)
        rr = np.random.default_rng(seed * 7 + T * 131 + Y)
        chosen = None
        for A in pool:
            if refuter_pass(D, A, T, Y, rr):
                chosen = A
                break
        if chosen is None:
            chosen = pool[0]
        res['Refuter-Select'] = oset_estimate(D, chosen, T, Y)
        ests = [oset_estimate(D, A, T, Y) for A in pool]
        kbest = int(np.argmin([abs(e[0] - tau) for e in ests]))
        res['Oracle-Pool'] = ests[kbest]
        res['Oracle-True'] = oset_estimate(D, Atrue, T, Y)
        for name, kw in variants.items():
            kw = dict(kw)
            no_prior = kw.pop('no_prior', False)
            ag = GraphCausalAgent(D, alpha_lmc=alpha, alpha_ict=alpha,
                                  prior_graphs=None if no_prior else cands, **kw)
            t1 = time.time()
            out = ag.run(pool, T, Y)
            res[name] = (out['tau'], out['se_agg'], out['decision'], out['n_verified'],
                         ag.n_verifications, time.time() - t1)
        for m, v in res.items():
            est, se = v[0], v[1]
            if m in variants:
                dec, nver, nv, rt = v[2], v[3], v[4], v[5]
            else:
                if se is not None and np.isfinite(se) and se > 0:
                    dec = int(np.sign(est)) if abs(est) > 1.96 * se else 0
                else:
                    dec = int(np.sign(est))
                nver, nv, rt = np.nan, np.nan, np.nan
            rows.append(dict(net=net, seed=seed, n=n, rho=rho, K=K, noise=noise, T=T, Y=Y,
                             tau=tau, method=m, est=est, se=se, dec=dec,
                             rae=abs(est - tau) / abs(tau), sign_ok=int(np.sign(est) == np.sign(tau)),
                             dec_ok=int(dec == np.sign(tau)) if dec != 0 else np.nan,
                             n_verified=nver, n_verifications=nv, runtime=rt,
                             shd_direct=shd(cands[0], Atrue), shd_pc=shd(Apc, Atrue),
                             shd_maj=shd(Amaj, Atrue), hide=hide_frac,
                             sdT=sd_all[T], sdY=sd_all[Y]))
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
    ap.add_argument('--out', default='results/exp1_main.csv')
    ap.add_argument('--main_only', action='store_true')
    ap.add_argument('--no_global', action='store_true')
    ap.add_argument('--hide', type=float, default=0.0)
    ap.add_argument('--variants', default='')
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)
    variants = {'CausalAgent': {}} if args.main_only else None
    if args.variants:
        variants = {k: AGENT_VARIANTS[k] for k in args.variants.split(';')}
    rows = []
    for net in args.nets.split(','):
        for seed in range(args.seeds):
            t0 = time.time()
            rows += run_one(net, seed, args.n, args.rho, args.K, args.Q, noise=args.noise,
                            variants=variants, alpha=args.alpha,
                            run_global=not args.no_global, hide_frac=args.hide)
            print(net, seed, f'{time.time() - t0:.1f}s', flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    g = df.groupby('method').agg(mRAE=('rae', 'median'), meanRAE=('rae', lambda x: np.mean(np.minimum(x, 2))),
                                 succ=('rae', lambda x: np.mean(x < 0.1)),
                                 sign=('sign_ok', 'mean'), cov=('dec', lambda x: np.mean(x != 0)),
                                 decacc=('dec_ok', 'mean'))
    print(g.sort_values('meanRAE').to_string())
