"""Combine the graph-benchmark runs (exp_graph.py and exp_repair.py), compute the
accuracy, decision and interval metrics, write tables/summary.json and draw the
benchmark, error-distribution and sensitivity figures."""
import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt

CAP = 2.0
NETS = ['ecoli70', 'magic-niab', 'magic-irri', 'arth150']
REPAIR_METHODS = ['PC-SEM-Refine', 'VGMA-Repair', 'VGMA-Repair (B=11)', 'VGMA-Repair (B=50)', 'CA sample-split',
       'PC-SEM-Refine (alpha=0.01)', 'PC-SEM-Refine (alpha=0.10)', 'PC-SEM-Refine (k=2)', 'PC-SEM-Refine (k=4)']
os.makedirs('tables', exist_ok=True)
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False})
LOG = []


def merge(old_f, new_f):
    """Add the repair-strategy rows of `new_f` to the benchmark rows of `old_f`.

    Only queries whose CausalAgent rows coincide in both files are kept, which guards
    against combining runs built from different data or proposals.
    """
    old = pd.read_csv(old_f)
    if not os.path.exists(new_f):
        return old
    new = pd.read_csv(new_f)
    key = ['net', 'seed', 'T', 'Y']
    a = old[old.method == 'CausalAgent'].set_index(key).est
    b = new[new.method == 'CausalAgent'].set_index(key).est
    j = a.to_frame('o').join(b.to_frame('n'), how='inner')
    LOG.append(f'{os.path.basename(new_f)}: CA rows matched {len(j)}/{len(b)}, max|diff|={np.max(np.abs(j.o - j.n)) if len(j) else np.nan:.2e}')
    new = new[new.method.isin(REPAIR_METHODS)]
    new = new.merge(j.reset_index()[key], on=key, how='inner')  # only completed, matched runs
    return pd.concat([old, new], ignore_index=True)


def metrics(df):
    out = {}
    for m, g in df.groupby('method'):
        rae = g.rae.values
        dec = g.dec.values
        truth = np.sign(g.tau.values)
        decided = dec != 0
        wrong = decided & (dec != truth)
        se = g.se.values.astype(float)
        fin = np.isfinite(se)
        lo, hi = g.est.values - 1.96 * se, g.est.values + 1.96 * se
        cov_ci = np.mean((g.tau.values[fin] >= lo[fin]) & (g.tau.values[fin] <= hi[fin])) if fin.any() else np.nan
        relw = np.median((hi - lo)[fin] / np.abs(g.tau.values[fin])) if fin.any() else np.nan
        out[m] = dict(mRAE=np.mean(np.minimum(rae, CAP)), medRAE=np.median(rae),
                      succ=np.mean(rae < 0.25), sign=g.sign_ok.mean(), cov=decided.mean(),
                      harm=wrong.mean(), selrisk=(wrong.sum() / decided.sum()) if decided.sum() else np.nan,
                      empcov=cov_ci, relwidth=relw, finite=fin.mean(), n=len(g))
    return pd.DataFrame(out).T


f3 = lambda x: '–' if (x is None or not np.isfinite(x)) else f'{x:.3f}'
J = {}

# ------------------------------------------------------------------ main graph table
d1 = merge('results/exp1_main.csv', 'results/rep_main.csv')
d1.to_csv('results/exp1_main_merged.csv', index=False)
Mall = metrics(d1)
Mnet = {net: metrics(d1[d1.net == net]) for net in NETS}
Mall.to_csv('tables/exp1_all_metrics.csv')
MAIN = ['Direct', 'Refuter-Select', 'PC-IDA', 'Self-Consistency', 'BIC-Select', 'Global-Falsify',
        'PC-SEM-Refine', 'VGMA-Repair', 'CausalAgent', 'Oracle-True']
rows = []
for m in MAIN:
    if m not in Mall.index:
        continue
    r = [m] + [f3(Mnet[net].loc[m, 'mRAE']) if m in Mnet[net].index else '–' for net in NETS]
    x = Mall.loc[m]
    r += [f3(x.mRAE), f3(x.succ), f3(x.sign), f3(x['cov']), f3(x.harm), f3(x.selrisk)]
    rows.append(r)
J['t2'] = rows
APPX = ['Unadjusted', 'PC-DAG', 'Oracle-Pool']
J['tA1'] = [[m] + [f3(Mnet[net].loc[m, 'mRAE']) for net in NETS] +
            [f3(Mall.loc[m, k]) for k in ['mRAE', 'medRAE', 'succ', 'sign', 'cov', 'harm']] for m in APPX]

# ------------------------------------------------------------------ ablation
old = pd.read_csv('results/exp1_main.csv')
ABL = ['CausalAgent', 'CA w/o L1 (LMC)', 'CA w/o L2 (ICT)', 'CA w/o repair', 'CA w/o prior',
       'CA global-LMC', 'CA top-1', 'CA mean-agg']
rt = old.groupby('method')[['n_verified', 'n_verifications', 'runtime']].mean()
J['t3'] = [[m, f3(Mall.loc[m, 'mRAE']), f3(Mall.loc[m, 'medRAE']), f3(Mall.loc[m, 'succ']),
            f3(Mall.loc[m, 'sign']), f3(Mall.loc[m, 'cov']), f'{rt.loc[m, "n_verified"]:.2f}',
            f'{rt.loc[m, "n_verifications"]:.1f}', f'{rt.loc[m, "runtime"]:.2f}'] for m in ABL]
m = 'CA ancestral-LMC'
J['tA2'] = [[m, f3(Mall.loc[m, 'mRAE']), f3(Mall.loc[m, 'medRAE']), f3(Mall.loc[m, 'succ']),
             f3(Mall.loc[m, 'sign']), f3(Mall.loc[m, 'cov']), f'{rt.loc[m, "n_verified"]:.2f}',
             f'{rt.loc[m, "n_verifications"]:.1f}', f'{rt.loc[m, "runtime"]:.2f}']]

# ------------------------------------------------------------------ repair efficiency
rep = pd.read_csv('results/rep_main.csv') if os.path.exists('results/rep_main.csv') else None
REP = []
if rep is not None:
    keys = set(map(tuple, d1[d1.method == 'PC-SEM-Refine'][['net', 'seed', 'T', 'Y']].values))
    rep = rep[[tuple(x) in keys for x in rep[['net', 'seed', 'T', 'Y']].values]]
    o = old[old.method == 'CA w/o repair']
    REP.append(['CA w/o repair', f3(Mall.loc['CA w/o repair', 'mRAE']), '0.000',
                f'{o.n_verified.mean():.2f}', '0.00', f'{o.n_verifications.mean():.1f}',
                f'{o.n_verifications.mean():.1f}', f'{o.runtime.mean():.2f}'])
    for mth in ['PC-SEM-Refine', 'VGMA-Repair (B=11)', 'VGMA-Repair', 'VGMA-Repair (B=50)', 'CausalAgent']:
        g = rep[rep.method == mth]
        if len(g) == 0:
            continue
        rr = g.n_repaired.sum() / max(g.n_init_fail.sum(), 1)
        lab = 'VGMA-Repair (B=25)' if mth == 'VGMA-Repair' else mth
        REP.append([lab, f3(Mall.loc[mth, 'mRAE']), f3(rr), f'{g.n_verified.mean():.2f}',
                    '–' if mth == 'PC-SEM-Refine' else f'{g.n_edits.mean():.2f}',
                    '0.0' if mth == 'PC-SEM-Refine' else f'{g.n_verifications.mean():.1f}',
                    f'{g.n_cand.mean():.1f}', f'{g.runtime.mean():.2f}'])
J['t_rep'] = REP

# ------------------------------------------------------------------ decision reliability
DR = ['Direct', 'Refuter-Select', 'Self-Consistency', 'BIC-Select', 'PC-SEM-Refine', 'VGMA-Repair',
      'CausalAgent', 'CA sample-split', 'Oracle-True']
J['t_dec'] = [[mm, f3(Mall.loc[mm, 'cov']), f3(Mall.loc[mm, 'harm']), f3(Mall.loc[mm, 'selrisk']),
               f3(Mall.loc[mm, 'empcov']), f3(Mall.loc[mm, 'relwidth'])] for mm in DR if mm in Mall.index]
# PC-SEM preset hyper-parameter check
J['tA3'] = [[mm.replace('alpha', 'α'), f3(Mall.loc[mm, 'mRAE']), f3(Mall.loc[mm, 'succ']), f3(Mall.loc[mm, 'sign']),
             f3(Mall.loc[mm, 'cov']), f3(Mall.loc[mm, 'harm'])]
            for mm in ['PC-SEM-Refine (alpha=0.01)', 'PC-SEM-Refine', 'PC-SEM-Refine (alpha=0.10)',
                       'PC-SEM-Refine (k=2)', 'PC-SEM-Refine (k=4)'] if mm in Mall.index]

# ------------------------------------------------------------------ robustness
ROB = ['Direct', 'PC-IDA', 'BIC-Select', 'Self-Consistency', 'PC-SEM-Refine', 'VGMA-Repair',
       'CA w/o L1 (LMC)', 'CA w/o L2 (ICT)', 'CA w/o repair', 'CausalAgent', 'Oracle-True']
rob = {}
for lab, of, nf in [('latent', 'results/exp5_hide0.1.csv', 'results/rep_hide0.1.csv'),
                    ('laplace', 'results/exp5_laplace.csv', 'results/rep_laplace.csv')]:
    dd = merge(of, nf)
    rob[lab] = metrics(dd)
    rob[lab].to_csv(f'tables/exp5_{lab}_metrics.csv')
J['t4'] = []
for mm in ROB:
    r = [mm]
    for lab in ['latent', 'laplace']:
        x = rob[lab].loc[mm] if mm in rob[lab].index else None
        r += ['–'] * 4 if x is None else [f3(x.mRAE), f3(x.succ), f3(x.sign), f3(x.harm)]
    J['t4'].append(r)

# ------------------------------------------------------------------ sensitivity
sens = {}
base = d1[d1.net.isin(['ecoli70', 'magic-niab']) & (d1.seed < 3)]
for key in ['n2000', 'rho0.3', 'K5']:
    sens[key] = metrics(base)
for f in sorted(glob.glob('results/sens_*.csv')):
    key = os.path.basename(f)[5:-4]
    if key.startswith('alpha'):
        sens[key] = metrics(pd.read_csv(f))
        continue
    sens[key] = metrics(merge(f, f'results/rep_sens_{key}.csv'))
SENS_M = ['Direct', 'PC-IDA', 'BIC-Select', 'Self-Consistency', 'PC-SEM-Refine', 'VGMA-Repair',
          'CA w/o repair', 'CausalAgent']
settings = ['n500', 'n1000', 'n2000', 'n5000', 'rho0.1', 'rho0.2', 'rho0.3', 'rho0.4', 'rho0.5',
            'K1', 'K3', 'K5', 'K9']
J['tA4'] = [[mm] + [f3(sens[s].loc[mm, 'mRAE']) if (s in sens and mm in sens[s].index) else '–'
                    for s in settings] for mm in SENS_M]
J['sens_alpha'] = {s: f3(sens[s].loc['CausalAgent', 'mRAE']) for s in ['alpha0.01', 'rho0.3', 'alpha0.1'] if s in sens}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
specs = [('n', [500, 1000, 2000, 5000], 'Sample size n'),
         ('rho', [0.1, 0.2, 0.3, 0.4, 0.5], 'Proposal error rate ρ'),
         ('K', [1, 3, 5, 9], 'Number of proposals K')]
STY = [('CausalAgent', dict(color='#c0392b', lw=2, marker='o')),
       ('VGMA-Repair', dict(color='#8e44ad', ls='--', marker='s')),
       ('PC-SEM-Refine', dict(color='#e84393', ls='-.', marker='d')),
       ('Self-Consistency', dict(color='#2980b9', marker='^')),
       ('Direct', dict(color='#7f8c8d', marker='v'))]
for ax, (p, vals, lab) in zip(axs, specs):
    for mm, st in STY:
        ys = [sens[f'{p}{v}'].loc[mm, 'mRAE'] if (f'{p}{v}' in sens and mm in sens[f'{p}{v}'].index) else np.nan
              for v in vals]
        xs = np.arange(len(vals)) if p == 'n' else vals
        ax.plot(xs, ys, label=mm, ms=3.5, **st)
    ax.set_xlabel(lab); ax.set_ylabel('Mean rel. abs. error')
    if p == 'n':
        ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels([str(v) for v in vals])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig('figures/fig4_sensitivity.png', dpi=300); plt.close(fig)

# ------------------------------------------------------------------ Fig 2 and Fig 3
meths = ['Direct', 'Refuter-Select', 'PC-IDA', 'Self-Consistency', 'BIC-Select', 'Global-Falsify',
         'PC-SEM-Refine', 'VGMA-Repair', 'CausalAgent']
cols = ['#2c3e50', '#95a5a6', '#16a085', '#2980b9', '#f39c12', '#f7dc6f', '#e84393', '#8e44ad', '#c0392b']
fig, ax = plt.subplots(figsize=(7.2, 2.9))
w = 0.8 / len(meths)
for i, mm in enumerate(meths):
    vals = [Mnet[net].loc[mm, 'mRAE'] if mm in Mnet[net].index else np.nan for net in NETS] + [Mall.loc[mm, 'mRAE']]
    ax.bar(np.arange(5) + i * w - 0.4 + w / 2, vals, w, label=mm, color=cols[i], edgecolor='k', lw=0.3)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(NETS + ['All'])
ax.set_ylabel('Mean relative abs. error (capped at 2)')
ax.legend(ncol=5, fontsize=6.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.24))
fig.tight_layout(); fig.savefig('figures/fig2_exp1_main.png', dpi=300); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for mm, st in [('Direct', dict(color='#2c3e50')), ('PC-IDA', dict(color='#16a085')),
               ('Self-Consistency', dict(color='#2980b9')), ('PC-SEM-Refine', dict(color='#e84393', ls='-.')),
               ('VGMA-Repair', dict(color='#8e44ad', ls='--')), ('CausalAgent', dict(color='#c0392b', lw=2)),
               ('Oracle-True', dict(color='#555555', ls=':'))]:
    x = np.sort(np.clip(d1[d1.method == mm].rae.values, 1e-3, CAP))
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=mm, lw=st.pop('lw', 1), **st)
ax.set_xscale('log'); ax.set_xlim(1e-3, CAP)
ax.set_xlabel('Relative absolute error'); ax.set_ylabel('Empirical CDF')
ax.legend(fontsize=6.3, frameon=False)
fig.tight_layout(); fig.savefig('figures/fig3_exp1_cdf.png', dpi=300); plt.close(fig)

# ------------------------------------------------------------------ IHDP split (main / appendix)
I = pd.read_csv('tables/exp3_ihdp.csv')
def irow(mm):
    r = [mm]
    for reg in ['random', 'targeted']:
        x = I[(I.regime == reg) & (I.method == mm)].iloc[0]
        r += [f3(x['mean']), f3(x['median']), f3(x['q90'])]
    return r
J['t5'] = [irow(mm) for mm in ['IPW-Full', 'AIPW-Full', 'T-learner-Full', 'Direct', 'Refuter-Select',
                               'Outcome-Fit-Select', 'Plan-Median', 'CA w/o ICT', 'CA w/o agreement',
                               'CA w/o repair', 'CausalAgent', 'Oracle-Plan']]
J['tA5'] = [irow(mm) for mm in ['OLS-Full', 'DML-Full', 'Plan-Average', 'CA top-1', 'CA mean-agg']]
old_json = json.load(open('tables/base_tables.json'))
J['t6'] = old_json['t6']
json.dump(J, open('tables/summary.json', 'w'), indent=1, ensure_ascii=False)
open('tables/merge_log.txt', 'w').write('\n'.join(LOG))
print('\n'.join(LOG))
pd.set_option('display.width', 220)
print(Mall.loc[[m for m in MAIN + ['CA sample-split'] if m in Mall.index]].round(3).to_string())
print(pd.DataFrame(REP).to_string())
