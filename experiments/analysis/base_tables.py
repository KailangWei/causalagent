"""Formatted per-method tables from the raw results (input to summary_tables.py)."""
import json

import numpy as np
import pandas as pd

f3 = lambda x: f'{x:.3f}'
J = {}
T = pd.read_csv('tables/exp1_main_by_net.csv')
M = ['Unadjusted','Direct','Refuter-Select','PC-DAG','PC-IDA','Self-Consistency','BIC-Select','Global-Falsify','CausalAgent','Oracle-Pool','Oracle-True']
rows = []
for m in M:
    r = [m]
    for net in ['ecoli70','magic-niab','magic-irri','arth150']:
        x = T[(T.net==net)&(T.method==m)].iloc[0]; r.append(f3(x.mRAE))
    x = T[(T.net=='All')&(T.method==m)].iloc[0]
    r += [f3(x.mRAE), f3(x.medRAE), f'{x.succ25:.3f}', f'{x.sign:.3f}', f'{x.harm:.3f}']
    rows.append(r)
J['t2'] = rows
A = pd.read_csv('tables/exp1_ablation.csv')
rows = []
for _, x in A.iterrows():
    rows.append([x.method, f3(x.mRAE), f3(x.medRAE), f'{x.succ25:.3f}', f'{x.sign:.3f}', f"{x['cov']:.3f}", f'{x.n_verified:.2f}', f'{x.n_verifications:.1f}', f'{x.runtime:.2f}'])
J['t3'] = rows
R = pd.read_csv('tables/exp5_robustness.csv')
rows = []
for m in ['Direct','PC-IDA','BIC-Select','Self-Consistency','CA w/o L1 (LMC)','CA w/o L2 (ICT)','CA w/o repair','CausalAgent','Oracle-True']:
    r = [m]
    for s in ['Latent 10%','Laplace noise']:
        x = R[(R.setting==s)&(R.method==m)].iloc[0]
        r += [f3(x.mRAE), f'{x.succ25:.3f}', f'{x.sign:.3f}']
    rows.append(r)
J['t4'] = rows
I = pd.read_csv('tables/exp3_ihdp.csv')
rows = []
for m in ['OLS-Full','IPW-Full','DML-Full','T-learner-Full','AIPW-Full','Direct','Refuter-Select','Outcome-Fit-Select','Plan-Average','Plan-Median','CA w/o ICT','CA w/o agreement','CA w/o repair','CA top-1','CA mean-agg','CausalAgent','Oracle-Plan']:
    r = [m]
    for reg in ['random','targeted']:
        x = I[(I.regime==reg)&(I.method==m)].iloc[0]
        r += [f3(x['mean']), f3(x['median']), f3(x['q90'])]
    rows.append(r)
J['t5'] = rows
L = pd.read_csv('tables/exp4_lalonde_full.csv'); B = pd.read_csv('tables/exp4_lalonde_boot.csv')
rows = []
for m in ['Unadjusted','Direct','Refuter-Select','Outcome-Fit-Select','Reg-DW','IPW-DW','Match-DW','AIPW-DW','Plan-Median','CausalAgent']:
    r = [m]
    for s in ['CPS','PSID']:
        x = L[(L['sample']==s)&(L.method==m)].iloc[0]
        se = '' if not np.isfinite(x.se) else f' ({x.se:.2f})'
        r.append(f'{x.est:.2f}{se}')
        b = B[(B['sample']==s)&(B.method==m)]
        if len(b):
            b = b.iloc[0]; r += [f'{b.mae:.2f}', f'{b.adopt:.2f}/{b.reject:.2f}/{b.abstain:.2f}']
        else:
            r += ['–', '–']
    rows.append(r)
J['t6'] = rows
json.dump(J, open('tables/base_tables.json','w'), indent=1, ensure_ascii=False)
print(json.dumps(J['t6'], ensure_ascii=False)[:1500])
