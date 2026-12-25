"""LaLonde job-training data (observational data with an experimental benchmark).  NSW (Dehejia-Wahba) treated units combined with
PSID or CPS comparison groups; target ATT; benchmark = experimental estimate."""
import argparse
import os
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from causalagent.agents.tabular import TabularEngine as TabularCausalAgent
from causalagent.datasets import load_lalonde
from causalagent.estimators import _gbm, _std, se_of

EST = ['Reg', 'IPW', 'AIPW', 'Match']
COLS = ['age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75',
        'age2', 'educ2', 're74sq', 're75sq']


def build(sample):
    """Design matrix, treatment, outcome (k$) and experimental benchmark ATT."""
    df, bench = load_lalonde(sample)
    return (df[COLS].values.astype(float), df.treat.values.astype(float),
            df.re78.values.astype(float), bench)


SETS = {
    'S1-demo': ['age', 'educ', 'black', 'hisp', 'married', 'nodegree'],
    'S2-demo+re75': ['age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75'],
    'S3-demo+re74+re75': ['age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75'],
    'S4-+unemp': ['age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75'],
    'S5-DW-full': COLS,
}
EXCL = [COLS.index(c) for c in ['re75', 'u75', 're75sq']]


def idx(names):
    return [COLS.index(c) for c in names]


def run(sample, X, t, y, bench, variants, seed=None, alpha=0.05, refuters=True):
    pseudo = [(X[:, COLS.index('re75')], EXCL)]
    plans = [dict(name=f'{sn}|{m}', Z=idx(Z), m=m) for sn, Z in SETS.items() for m in EST]
    base = TabularCausalAgent(X, t, y, estimand='ATT', alpha=alpha, pseudo=pseudo,
                              ref_set=list(range(len(COLS))))
    ests = {}
    for pl in plans:
        tau, IF, _ = base.execute(pl['Z'], pl['m'])
        ests[pl['name']] = (tau, se_of(IF))
    res = {}
    res['Unadjusted'] = (y[t == 1].mean() - y[t == 0].mean(), np.nan)
    for m in EST:
        res[f'{m}-DW'] = ests[f'S5-DW-full|{m}']
    res['Direct'] = ests['S1-demo|Reg']
    res['Plan-Median'] = (float(np.median([v[0] for v in ests.values()])), np.nan)
    sc = {}
    for pl in plans:
        if pl['m'] in ('IPW', 'Match'):
            continue
        Xz = _std(X[:, pl['Z']])
        mdl = LinearRegression() if pl['m'] == 'Reg' else _gbm()
        key = (tuple(pl['Z']), pl['m'] == 'Reg')
        if key not in sc:
            sc[key] = -cross_val_score(mdl, np.c_[t, Xz], y, cv=KFold(3, shuffle=True, random_state=0),
                                       scoring='neg_mean_squared_error').mean()
        pl['cv'] = sc[key]
    best = min([pl for pl in plans if 'cv' in pl], key=lambda pl: pl['cv'])
    res['Outcome-Fit-Select'] = ests[best['name']]
    # DoWhy-style refuters: placebo treatment + random common cause
    rr = np.random.default_rng(7 if seed is None else seed)
    chosen = None
    for pl in (plans if refuters else []):
        tau, se = ests[pl['name']]
        tp = rr.permutation(t)
        a2 = TabularCausalAgent(X, tp, y, estimand='ATT')
        t2, I2, _ = a2.execute(pl['Z'], pl['m'])
        a3 = TabularCausalAgent(np.c_[X, rr.standard_normal(len(t))], t, y, estimand='ATT')
        t3, _, _ = a3.execute(pl['Z'] + [X.shape[1]], pl['m'])
        if abs(t2) < 1.96 * se_of(I2) and abs(t3 - tau) < 1.96 * se:
            chosen = pl
            break
    if refuters:
        res['Refuter-Select'] = ests[(chosen or plans[0])['name']]
    outs = {}
    for name, kw in variants.items():
        ag = TabularCausalAgent(X, t, y, estimand='ATT', alpha=alpha, pseudo=pseudo,
                                ref_set=list(range(len(COLS))), **kw)
        ag.cache = dict(base.cache)
        out = ag.run([dict(Z=pl['Z'], m=pl['m']) for pl in plans])
        res[name] = (out['tau'], out['se_agg'])
        outs[name] = (out, ag)
    return res, ests, outs, plans


VARIANTS = {'CausalAgent': {}, 'CA w/o ICT': dict(use_ict=False),
            'CA w/o pseudo-outcome': dict(use_pseudo=False),
            'CA w/o agreement': dict(use_agree=False), 'CA w/o overlap': dict(use_overlap=False),
            'CA w/o repair': dict(repair=False)}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', default='PSID,CPS')
    ap.add_argument('--boot', type=int, default=0)
    ap.add_argument('--out', default='results/exp4_lalonde')
    ap.add_argument('--skip_full', action='store_true')
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)
    for sample in args.samples.split(','):
        X, t, y, bench = build(sample)
        print(sample, X.shape, 'treated', int(t.sum()), 'benchmark ATT (k$)', round(bench, 4), flush=True)
        t0 = time.time()
        res, ests, outs, plans = run(sample, X, t, y, bench, VARIANTS)
        print('time', round(time.time() - t0, 1))
        rows = [dict(sample=sample, method=k, est=v[0], se=v[1], bench=bench, abs_err=abs(v[0] - bench))
                for k, v in res.items()]
        pd.DataFrame(rows).to_csv(f'{args.out}_{sample}_full.csv', index=False)
        prow = []
        out, ag = outs['CausalAgent']
        for o, pl in zip(out['plans'], plans):
            prow.append(dict(sample=sample, plan=pl['name'], raw_est=ests[pl['name']][0],
                             raw_se=ests[pl['name']][1], final_m=o['plan']['m'],
                             final_nZ=len(o['plan']['Z']), trim=o['plan'].get('trim', -1),
                             final_est=o['cert']['tau'], passed=o['cert']['passed'],
                             trace='/'.join(o['trace']),
                             **{f'chk_{a}': b for a, b in o['cert']['checks'].items()}))
        pd.DataFrame(prow).to_csv(f'{args.out}_{sample}_plans.csv', index=False)
        print(pd.DataFrame(rows).sort_values('abs_err').to_string())
        print(pd.DataFrame(prow)[['plan', 'raw_est', 'final_est', 'passed', 'trace'] +
                                 [c for c in pd.DataFrame(prow).columns if c.startswith('chk')]].to_string())
        if args.boot > 0:
            brow = []
            for b in range(args.boot):
                rng = np.random.default_rng(10_000 + b)
                ii = rng.integers(0, len(t), len(t))
                r, _, o2, _ = run(sample, X[ii], t[ii], y[ii], bench, {'CausalAgent': {}}, seed=b,
                                  refuters=False)
                out = o2['CausalAgent'][0]
                ag = o2['CausalAgent'][1]
                for k, v in r.items():
                    dec = None
                    if k == 'CausalAgent':
                        dec = ag.decide(out, 0.0)
                    else:
                        se = v[1]
                        if se is not None and np.isfinite(se) and se > 0:
                            dec = 1 if v[0] - 1.96 * se > 0 else (-1 if v[0] + 1.96 * se < 0 else 0)
                        else:
                            dec = int(np.sign(v[0]))
                    brow.append(dict(sample=sample, boot=b, method=k, est=v[0], se=v[1],
                                     abs_err=abs(v[0] - bench), dec=dec,
                                     n_verified=out['n_verified'] if k == 'CausalAgent' else np.nan))
                pd.DataFrame(brow).to_csv(f'{args.out}_{sample}_boot.csv', index=False)
                print('boot', b, flush=True)
