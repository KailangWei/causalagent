"""Aggregate results into tables (CSV/markdown) and figures (PNG)."""
import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs('figures', exist_ok=True)
os.makedirs('tables', exist_ok=True)
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False})
CAP = 2.0
NETS = ['ecoli70', 'magic-niab', 'magic-irri', 'arth150']
MAIN = ['Unadjusted', 'Direct', 'Refuter-Select', 'Self-Consistency', 'PC-DAG', 'PC-IDA',
        'BIC-Select', 'Global-Falsify', 'CausalAgent']
ABL = ['CausalAgent', 'CA w/o L1 (LMC)', 'CA w/o L2 (ICT)', 'CA w/o repair', 'CA w/o prior',
       'CA global-LMC', 'CA ancestral-LMC', 'CA top-1', 'CA mean-agg']
summary = {}


def agg_graph(df):
    g = df.groupby('method')
    out = pd.DataFrame({
        'mRAE': g.rae.apply(lambda x: np.mean(np.minimum(x, CAP))),
        'medRAE': g.rae.median(),
        'succ10': g.rae.apply(lambda x: np.mean(x < 0.1)),
        'succ25': g.rae.apply(lambda x: np.mean(x < 0.25)),
        'sign': g.sign_ok.mean(),
        'cov': g.dec.apply(lambda x: np.mean(x != 0)),
        'selacc': g.dec_ok.mean(),
        'n': g.size()})
    # harmful decisions: decided and wrong, as fraction of all queries
    hw = df.assign(h=(df.dec != 0) & (df.dec_ok == 0)).groupby('method').h.mean()
    out['harm'] = hw
    return out


# ------------------------------------------------------------------ Exp1 main
if os.path.exists('results/exp1_main.csv'):
    d1 = pd.read_csv('results/exp1_main.csv')
    tabs = []
    for net in NETS + ['All']:
        sub = d1 if net == 'All' else d1[d1.net == net]
        if len(sub) == 0:
            continue
        a = agg_graph(sub)
        a['net'] = net
        tabs.append(a.reset_index())
    T1 = pd.concat(tabs)
    T1.to_csv('tables/exp1_main_by_net.csv', index=False)
    summary['exp1_n_queries'] = int(d1[d1.method == 'CausalAgent'].shape[0])
    # figure: grouped bars mRAE per network
    meths = [m for m in MAIN if m in d1.method.unique()]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.8 / len(meths)
    cols = ['#95a5a6', '#2c3e50', '#7f8c8d', '#2980b9', '#8e44ad', '#16a085', '#f39c12', '#d4ac0d', '#c0392b']
    for i, m in enumerate(meths):
        vals = [T1[(T1.net == net) & (T1.method == m)].mRAE.values[0] if len(T1[(T1.net == net) & (T1.method == m)]) else np.nan
                for net in NETS + ['All']]
        ax.bar(np.arange(5) + i * w - 0.4 + w / 2, vals, w, label=m,
               color='#c0392b' if m == 'CausalAgent' else cols[i % len(cols)], edgecolor='k', lw=0.3)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(NETS + ['All'])
    ax.set_ylabel('Mean relative abs. error (capped at 2)')
    ax.legend(ncol=5, fontsize=6.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout(); fig.savefig('figures/fig2_exp1_main.png', dpi=300); plt.close(fig)
    # ablation table
    A = agg_graph(d1[d1.method.isin(ABL)]).loc[[m for m in ABL if m in d1.method.unique()]]
    rt = d1[d1.method.isin(ABL)].groupby('method')[['n_verified', 'n_verifications', 'runtime']].mean()
    A = A.join(rt)
    A.to_csv('tables/exp1_ablation.csv')
    # error CDF figure
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in ['Direct', 'Self-Consistency', 'BIC-Select', 'PC-IDA', 'CausalAgent', 'Oracle-True']:
        if m not in d1.method.unique():
            continue
        x = np.sort(np.clip(d1[d1.method == m].rae.values, 1e-3, CAP))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=m,
                lw=2 if m == 'CausalAgent' else 1, color='#c0392b' if m == 'CausalAgent' else None,
                ls='--' if m == 'Oracle-True' else '-')
    ax.set_xscale('log'); ax.set_xlim(1e-3, CAP)
    ax.set_xlabel('Relative absolute error'); ax.set_ylabel('Empirical CDF')
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig('figures/fig3_exp1_cdf.png', dpi=300); plt.close(fig)

# ------------------------------------------------------------------ robustness
rob = []
for f, lab in [('results/exp5_hide0.1.csv', 'Latent 10%'), ('results/exp5_hide0.2.csv', 'Latent 20%'),
               ('results/exp5_laplace.csv', 'Laplace noise'), ('results/exp5_uniform.csv', 'Uniform noise')]:
    if os.path.exists(f):
        d = pd.read_csv(f)
        a = agg_graph(d); a['setting'] = lab
        rob.append(a.reset_index())
if rob:
    R = pd.concat(rob); R.to_csv('tables/exp5_robustness.csv', index=False)

# ------------------------------------------------------------------ sensitivity
sens = []
for f in sorted(glob.glob('results/sens_*.csv')):
    d = pd.read_csv(f)
    key = os.path.basename(f)[5:-4]
    a = agg_graph(d); a['setting'] = key
    sens.append(a.reset_index())
if os.path.exists('results/exp1_main.csv'):
    base = d1[d1.net.isin(['ecoli70', 'magic-niab']) & (d1.seed < 3)]
    for key in ['n2000', 'rho0.3', 'K5', 'alpha0.05']:
        a = agg_graph(base); a['setting'] = key; sens.append(a.reset_index())
if sens:
    S = pd.concat(sens); S.to_csv('tables/sensitivity.csv', index=False)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    specs = [('n', [500, 1000, 2000, 5000], 'Sample size n'),
             ('rho', [0.1, 0.2, 0.3, 0.4, 0.5], 'Proposal error rate ρ'),
             ('K', [1, 3, 5, 9], 'Number of proposals K')]
    for ax, (p, vals, lab) in zip(axs, specs):
        for m, st in [('CausalAgent', dict(color='#c0392b', lw=2, marker='o')),
                      ('CA w/o repair', dict(color='#e67e22', ls='--', marker='s')),
                      ('Self-Consistency', dict(color='#2980b9', marker='^')),
                      ('Direct', dict(color='#7f8c8d', marker='v')),
                      ('PC-IDA', dict(color='#27ae60', marker='d'))]:
            ys = []
            for v in vals:
                key = f'{p}{v}'
                r = S[(S.setting == key) & (S.method == m)]
                ys.append(r.mRAE.values[0] if len(r) else np.nan)
            xs = np.arange(len(vals)) if p == 'n' else vals
            ax.plot(xs, ys, label=m, ms=3.5, **st)
        ax.set_xlabel(lab); ax.set_ylabel('Mean rel. abs. error')
        if p == 'n':
            ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels([str(v) for v in vals])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig('figures/fig4_sensitivity.png', dpi=300); plt.close(fig)

# ------------------------------------------------------------------ IHDP
ihdp = []
for reg in ['random', 'targeted']:
    f = f'results/exp3_ihdp_{reg}.csv'
    if os.path.exists(f):
        d = pd.read_csv(f)
        g = d.groupby('method').abs_err
        t = pd.DataFrame({'mean': g.mean(), 'median': g.median(), 'std': g.std(),
                          'q90': g.quantile(0.9), 'n': g.size()})
        t['regime'] = reg
        ihdp.append(t.reset_index())
if ihdp:
    I = pd.concat(ihdp); I.to_csv('tables/exp3_ihdp.csv', index=False)
    order = ['OLS-Full', 'IPW-Full', 'DML-Full', 'T-learner-Full', 'AIPW-Full', 'Direct',
             'Refuter-Select', 'Outcome-Fit-Select', 'Plan-Median', 'CausalAgent']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, reg in zip(axs, ['random', 'targeted']):
        f = f'results/exp3_ihdp_{reg}.csv'
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        data = [d[d.method == m].abs_err.values for m in order if m in d.method.unique()]
        labs = [m for m in order if m in d.method.unique()]
        bp = ax.boxplot(data, vert=True, showfliers=False, patch_artist=True)
        for i, b in enumerate(bp['boxes']):
            b.set_facecolor('#e74c3c' if labs[i] == 'CausalAgent' else '#d5dbdb')
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, rotation=60, ha='right', fontsize=6.5)
        ax.set_title(f'IHDP, {reg} proposer errors', fontsize=8)
        ax.set_yscale('log')
    axs[0].set_ylabel('|ATE error|')
    fig.tight_layout(); fig.savefig('figures/fig5_ihdp.png', dpi=300); plt.close(fig)

# ------------------------------------------------------------------ LaLonde
lal = []
for s in ['PSID', 'CPS']:
    f = f'results/exp4_lalonde_{s}_full.csv'
    if os.path.exists(f):
        lal.append(pd.read_csv(f))
if lal:
    L = pd.concat(lal); L.to_csv('tables/exp4_lalonde_full.csv', index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=False)
    for ax, s in zip(axs, ['CPS', 'PSID']):
        d = L[L['sample'] == s]
        ms = ['Unadjusted', 'Direct', 'Refuter-Select', 'Outcome-Fit-Select', 'Reg-DW', 'IPW-DW',
              'Match-DW', 'AIPW-DW', 'Plan-Median', 'CausalAgent']
        ms = [m for m in ms if m in d.method.values]
        for i, m in enumerate(ms):
            r = d[d.method == m].iloc[0]
            se = r.se if np.isfinite(r.se) else 0
            ax.errorbar(r.est, i, xerr=1.96 * se if se > 0 else None, fmt='o',
                        color='#c0392b' if m == 'CausalAgent' else '#34495e', ms=4, capsize=2)
        ax.axvline(d.bench.iloc[0], color='#27ae60', ls='--', lw=1, label='Experimental benchmark')
        ax.axvline(0, color='grey', lw=0.5)
        ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=7)
        ax.set_xlabel('ATT on 1978 earnings (k$)'); ax.set_title(f'NSW treated vs. {s} comparison', fontsize=8)
    axs[0].legend(fontsize=6.5, frameon=False, loc='lower right')
    fig.tight_layout(); fig.savefig('figures/fig6_lalonde.png', dpi=300); plt.close(fig)
lb = []
for s in ['PSID', 'CPS']:
    f = f'results/exp4_lalonde_{s}_boot.csv'
    if os.path.exists(f):
        d = pd.read_csv(f)
        g = d.groupby('method')
        t = pd.DataFrame({'mae': g.abs_err.mean(), 'adopt': g.dec.apply(lambda x: np.mean(x == 1)),
                          'reject': g.dec.apply(lambda x: np.mean(x == -1)),
                          'abstain': g.dec.apply(lambda x: np.mean(x == 0)), 'B': g.size()})
        t['sample'] = s
        lb.append(t.reset_index())
if lb:
    LB = pd.concat(lb); LB.to_csv('tables/exp4_lalonde_boot.csv', index=False)

# ------------------------------------------------------------------ framework figure
fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 40)


def box(x, y, w, h, txt, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4', fc=fc, ec='k', lw=0.6))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=6.8)


def arr(x1, y1, x2, y2, txt=''):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=0.8))
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, txt, fontsize=6, ha='center')


box(1, 24, 15, 12, 'Task\n(data, T, Y,\nestimand,\ndecision rule)', '#ecf0f1')
box(21, 24, 17, 12, 'Proposer\nknowledge graphs /\ncovariate sets,\ndiscovery tools', '#d6eaf8')
box(43, 24, 15, 12, 'Executor\nadjustment sets,\nestimators,\ninfluence functions', '#d5f5e3')
box(63, 21, 17, 18, 'Typed verifier\nL1 structural: query-\nlocal Markov tests\nL2 identification: ICT,\nnegative controls\nL3 estimation: agree-\nment, overlap', '#fdebd0')
box(84, 24, 15, 12, 'Verified\nconsensus +\nselective\ndecision', '#fadbd8')
box(57, 3, 22, 10, 'Verification-guided repair\n(edge add/reverse/delete under\npenalised likelihood + prior;\naugment Z, trim, switch to DR)', '#e8daef')
arr(16.5, 30, 20.5, 30); arr(38.5, 30, 42.5, 30); arr(58.5, 30, 62.5, 30); arr(80.5, 30, 83.5, 30, 'pass')
arr(71, 20.5, 71, 13.5, 'fail'); arr(57, 8, 50, 8); ax.plot([50, 50], [8, 23.5], color='k', lw=0.8)
ax.annotate('', xy=(50, 23.6), xytext=(50, 20), arrowprops=dict(arrowstyle='->', lw=0.8))
ax.text(45, 15, 're-execute', fontsize=6, rotation=90)
fig.tight_layout(); fig.savefig('figures/fig1_framework.png', dpi=300); plt.close(fig)

json.dump(summary, open('tables/summary.json', 'w'), indent=1)
print('done')
