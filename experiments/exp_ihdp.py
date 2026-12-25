"""IHDP (50 replications): verification of imperfect covariate-set and estimator
proposals, with random or targeted omission of covariates."""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegressionCV
from sklearn.model_selection import KFold, cross_val_score

from causalagent.agents.tabular import TabularEngine as TabularCausalAgent
from causalagent.datasets import load_ihdp
from causalagent.estimators import _gbm, _std, se_of

EST = ['OLS', 'IPW', 'AIPW', 'DML', 'T-learner']


def load(i, with_mu=False):
    r = load_ihdp(i)
    t, y, mu0, mu1, X = r.t, r.y, r.mu0, r.mu1, r.X
    if with_mu:
        return X, t, y, float(np.mean(mu1 - mu0)), mu0
    return X, t, y, float(np.mean(mu1 - mu0))


def confounding_strength(X, t, mu0):
    sd = X.std(0) + 1e-12
    smd = np.abs(X[t == 1].mean(0) - X[t == 0].mean(0)) / sd
    cy = np.abs([np.corrcoef(X[:, j], mu0)[0, 1] if X[:, j].std() > 0 else 0 for j in range(X.shape[1])])
    return smd * cy


def propose_sets(X, t, y, rng, K=3, rho=0.3, blind=None):
    """Imperfect-knowledge proposer.  Each covariate is omitted w.p. rho; covariates
    in `blind` (systematic blind spots) are omitted from every proposal."""
    p = X.shape[1]
    blind = set() if blind is None else set(blind)
    sets = []
    for k in range(K):
        keep = [j for j in range(p) if rng.random() > rho and j not in blind]
        sets.append(('Knowledge-%d' % (k + 1), keep))
    Xs = _std(X)
    las = LassoCV(cv=5, random_state=0).fit(np.c_[t, Xs], y)
    sy = [j for j in range(p) if abs(las.coef_[j + 1]) > 1e-8]
    sets.append(('Lasso-Y', sy))
    lt = LogisticRegressionCV(Cs=10, penalty='l1', solver='liblinear', cv=5, random_state=0).fit(Xs, t)
    st = [j for j in range(p) if abs(lt.coef_[0, j]) > 1e-8]
    sets.append(('Double-Sel', sorted(set(sy) | set(st))))
    sets.append(('Full', list(range(p))))
    return sets


def refuters_pass(agent, Z, m, rng):
    tau, IF, _ = agent.execute(Z, m)
    se = se_of(IF)
    # placebo treatment
    tp = rng.permutation(agent.t)
    a2 = TabularCausalAgent(agent.X, tp, agent.y)
    t2, I2, _ = a2.execute(Z, m)
    ok1 = abs(t2) < 1.96 * se_of(I2)
    # random common cause
    a3 = TabularCausalAgent(np.c_[agent.X, rng.standard_normal(agent.n)], agent.t, agent.y)
    t3, _, _ = a3.execute(list(Z) + [agent.p], m)
    ok2 = abs(t3 - tau) < 1.96 * se
    return ok1 and ok2


def outcome_cv_mse(X, t, y, Z, m):
    Xz = _std(X[:, Z]) if len(Z) else np.zeros((len(t), 0))
    M = np.c_[t, Xz]
    model = LinearRegression() if m == 'OLS' else _gbm()
    return -cross_val_score(model, M, y, cv=KFold(3, shuffle=True, random_state=0),
                            scoring='neg_mean_squared_error').mean()


VARIANTS = {
    'CausalAgent': {},
    'CA w/o ICT': dict(use_ict=False),
    'CA w/o agreement': dict(use_agree=False),
    'CA w/o repair': dict(repair=False),
    'CA top-1': dict(aggregate='top1'),
    'CA mean-agg': dict(aggregate='mean'),
}


def run(i, K=3, rho=0.3, variants=VARIANTS, alpha=0.05, regime='random', n_blind=6):
    X, t, y, tau_true, mu0 = load(i, with_mu=True)
    rng = np.random.default_rng(i)
    blind = None
    if regime == 'targeted':
        blind = list(np.argsort(-confounding_strength(X, t, mu0))[:n_blind])
    sets = propose_sets(X, t, y, rng, K=K, rho=rho, blind=blind)
    plans = [dict(name=f'{sn}|{m}', Z=Z, m=m) for sn, Z in sets for m in EST]
    rows = []
    base = TabularCausalAgent(X, t, y, alpha=alpha)
    ests = {}
    for pl in plans:
        tau, IF, _ = base.execute(pl['Z'], pl['m'])
        ests[pl['name']] = (tau, se_of(IF))
    res = {}
    for m in EST:
        res[f'{m}-Full'] = ests[f'Full|{m}']
    res['Direct'] = ests['Knowledge-1|AIPW']
    res['Plan-Average'] = (float(np.mean([v[0] for v in ests.values()])), np.nan)
    res['Plan-Median'] = (float(np.median([v[0] for v in ests.values()])), np.nan)
    # outcome-fit selection
    sc = {}
    for pl in plans:
        if pl['m'] == 'IPW':
            continue
        key = (tuple(pl['Z']), 'OLS' if pl['m'] == 'OLS' else 'GBM')
        if key not in sc:
            sc[key] = outcome_cv_mse(X, t, y, pl['Z'], pl['m'])
        pl['cv'] = sc[key]
    best = min([pl for pl in plans if 'cv' in pl], key=lambda pl: pl['cv'])
    res['Outcome-Fit-Select'] = ests[best['name']]
    rr = np.random.default_rng(100 + i)
    chosen = next((pl for pl in plans if refuters_pass(base, pl['Z'], pl['m'], rr)), plans[0])
    res['Refuter-Select'] = ests[chosen['name']]
    kb = min(ests, key=lambda k: abs(ests[k][0] - tau_true))
    res['Oracle-Plan'] = ests[kb]
    info = {}
    for name, kw in variants.items():
        ag = TabularCausalAgent(X, t, y, alpha=alpha, **kw)
        ag.cache = dict(base.cache)
        t0 = time.time()
        out = ag.run([dict(Z=pl['Z'], m=pl['m']) for pl in plans])
        res[name] = (out['tau'], out['se_agg'])
        info[name] = (out['n_verified'], time.time() - t0, out)
    for m, (est, se) in res.items():
        rows.append(dict(rep=i, method=m, est=est, se=se, tau=tau_true,
                         abs_err=abs(est - tau_true),
                         n_verified=info[m][0] if m in info else np.nan,
                         runtime=info[m][1] if m in info else np.nan))
    return rows, info['CausalAgent'][2] if 'CausalAgent' in info else None, ests


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=50)
    ap.add_argument('--rho', type=float, default=0.3)
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--out', default='results/exp3_ihdp.csv')
    ap.add_argument('--main_only', action='store_true')
    ap.add_argument('--regime', default='random')
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)
    allrows, planrows = [], []
    variants = {'CausalAgent': {}} if args.main_only else VARIANTS
    for i in range(1, args.reps + 1):
        t0 = time.time()
        rows, out, ests = run(i, K=args.K, rho=args.rho, variants=variants, regime=args.regime)
        for r in rows:
            r['regime'] = args.regime
        allrows += rows
        for o in out['plans']:
            planrows.append(dict(rep=i, k=o['k'], m=o['plan']['m'], nZ=len(o['plan']['Z']),
                                 passed=o['cert']['passed'], tau=o['cert']['tau'],
                                 trace='/'.join(o['trace']),
                                 **{f'chk_{a}': b for a, b in o['cert']['checks'].items()}))
        for k, (e, s) in ests.items():
            planrows.append(dict(rep=i, k=-1, plan=k, tau=e, se=s, raw=True))
        print(i, f'{time.time() - t0:.1f}s', flush=True)
        pd.DataFrame(allrows).to_csv(args.out, index=False)
        pd.DataFrame(planrows).to_csv(args.out.replace('.csv', '_plans.csv'), index=False)
    df = pd.DataFrame(allrows)
    print(df.groupby('method').abs_err.agg(['mean', 'median', 'std']).sort_values('mean').to_string())
