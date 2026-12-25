"""Structural diagnostics of PC-SEM-Refine and CausalAgent repairs on the main graph benchmark:
skeleton false positives / false negatives and reversed edges of the pooled graphs before
and after refinement, overall and inside the query identification region An({T,Y})."""
import numpy as np
import pandas as pd
from exp_repair import build

from causalagent.agents.graph import GraphEngine as GraphCausalAgent
from causalagent.baselines.pcsem import pc_sem_refine_graphs
from causalagent.graphs import ancestors
from causalagent.stats import Data

rows = []
for net in ['ecoli70', 'magic-niab', 'magic-irri', 'arth150']:
    for seed in range(5):
        X, Atrue, TE, qs, cands, pool = build(net, seed, 2000, 0.3, 5, 10, 'gauss', 0.0)
        D = Data(X)
        refined, _ = pc_sem_refine_graphs(D, pool)
        skT = (Atrue | Atrue.T).astype(bool)
        for (T, Y) in qs:
            R = sorted(ancestors(Atrue, [T, Y]))
            ag = GraphCausalAgent(D, prior_graphs=cands)
            out = ag.run(pool, T, Y)
            for k, (A0, A1) in enumerate(zip(pool, refined)):
                A2 = out['plans'][k]['A']
                for lab, G in (('prior', A0), ('pcsem', A1), ('ca', A2)):
                    sk = (G | G.T).astype(bool)
                    sub = np.ix_(R, R)
                    fp = np.triu(sk[sub] & ~skT[sub]).sum()
                    fn = np.triu(~sk[sub] & skT[sub]).sum()
                    rev = ((G[sub] == 1) & (Atrue.T[sub] == 1)).sum()
                    rows.append(dict(net=net, seed=seed, T=T, Y=Y, k=k, graph=lab, fp=fp, fn=fn, rev=rev))
        print(net, seed, flush=True)
df = pd.DataFrame(rows)
df.to_csv('results/diag_refine.csv', index=False)
print(df.groupby('graph')[['fp', 'fn', 'rev']].mean().round(3).to_string())
