"""Paired comparison of estimators on a COMMON set of problems, cluster bootstrap over (target, cond).
python analyze.py results/<eval>/estimates_long.csv [--conds SB,ST,...] [--methods A,B,...]
"""
import sys, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--conds', default=None)
ap.add_argument('--methods', default=None); ap.add_argument('--ref', default=None); ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--metrics', default='prev,sens,spec,ppv,auroc'); ap.add_argument('--out', default=None)
a = ap.parse_args()
d = pd.read_csv(a.csv)
if a.conds: d = d[d.cond.isin(a.conds.split(','))]
meths = a.methods.split(',') if a.methods else sorted(d.method.unique())
d = d[d.method.isin(meths)]
key = ['source', 'seed', 'target', 'cond']
rng = np.random.RandomState(0)
rows = []
for met in a.metrics.split(','):
    x = d[d.metric == met].pivot_table(index=key, columns='method', values='abs_err')
    x = x[[m for m in meths if m in x.columns]].dropna()
    if len(x) == 0: continue
    cl = x.index.droplevel(['source', 'seed']).to_numpy()
    clusters = pd.Series(range(len(x))).groupby([str(c) for c in cl]).apply(list).tolist()
    boot = []
    for _ in range(a.B):
        idx = np.concatenate([clusters[i] for i in rng.randint(len(clusters), size=len(clusters))])
        boot.append(x.iloc[idx].mean().values)
    boot = np.array(boot)
    for j, m in enumerate(x.columns):
        r = dict(metric=met, method=m, n_prob=len(x), n_clusters=len(clusters), MAE=x[m].mean(),
                 lo=np.percentile(boot[:, j], 2.5), hi=np.percentile(boot[:, j], 97.5))
        if a.ref and a.ref in x.columns:
            k = list(x.columns).index(a.ref); diff = boot[:, j] - boot[:, k]
            r['d_vs_ref'] = x[m].mean() - x[a.ref].mean(); r['p_better'] = float((diff < 0).mean())
        rows.append(r)
R = pd.DataFrame(rows)
pd.set_option('display.width', 200)
for met, g in R.groupby('metric', sort=False):
    print(f'--- {met}  (problems={g.n_prob.iloc[0]}, clusters={g.n_clusters.iloc[0]})')
    print(g.drop(columns=['metric', 'n_prob', 'n_clusters']).sort_values('MAE').round(4).to_string(index=False))
if a.out: R.to_csv(a.out, index=False)
