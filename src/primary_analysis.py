"""Pre-registered primary analysis (protocol v2): PA composite (LPM for scalar-defined conditions, PA-EM(ci) for AF)
vs CBPE and CM-ATC; paired bootstrap over problems clustered by (source site, condition).
python primary_analysis.py results/<eval>/estimates_long.csv [--strata]"""
import sys, numpy as np, pandas as pd
f = sys.argv[1]
d = pd.read_csv(f)
pa = d[((d.method == 'LPM') & (d.cond != 'AF')) | ((d.method == 'PA-EM(ci)') & (d.cond == 'AF'))].copy(); pa['method'] = 'PA'
d = pd.concat([d, pa])
M = ['PA', 'CBPE', 'CM-ATC', 'CM-DoC', 'LS-EM', 'BBSE', 'Rule-ref', 'Rule-ref(calib)', 'Source']
key = ['source', 'seed', 'target', 'cond']
rng = np.random.RandomState(0)
out = []
def run(sub, label):
    for met in ['ppv', 'spec', 'sens', 'prev', 'auroc']:
        x = sub[(sub.metric == met) & sub.method.isin(M)].pivot_table(index=key, columns='method', values='abs_err')
        cols = [m for m in M if m in x.columns and x[m].notna().mean() > 0.9]
        x = x[cols].dropna()
        if len(x) < 3 or 'PA' not in x: continue
        cl = np.array([f'{i[0]}|{i[3]}' for i in x.index]); uc = np.unique(cl); G = [np.where(cl == u)[0] for u in uc]
        B = np.array([x.iloc[np.concatenate([G[i] for i in rng.randint(len(G), size=len(G))])].mean().values for _ in range(2000)])
        for j, m in enumerate(cols):
            r = dict(stratum=label, metric=met, method=m, n_problems=len(x), n_clusters=len(uc), MAE=x[m].mean(),
                     lo=np.percentile(B[:, j], 2.5), hi=np.percentile(B[:, j], 97.5))
            k = cols.index('PA'); r['P(PA better)'] = float((B[:, k] < B[:, j]).mean()) if m != 'PA' else np.nan
            out.append(r)
run(d, 'all')
if '--strata' in sys.argv:
    for s in sorted(d.source.unique()): run(d[d.source == s], f'source={s}')
    for c in sorted(d.cond.unique()): run(d[d.cond == c], f'cond={c}')
R = pd.DataFrame(out)
R.to_csv(f.replace('estimates_long.csv', 'primary_analysis.csv'), index=False)
pd.set_option('display.width', 220)
for (s, met), g in R.groupby(['stratum', 'metric'], sort=False):
    print(f'== {s} | {met} (problems={g.n_problems.iloc[0]}, clusters={g.n_clusters.iloc[0]})')
    print(g[['method', 'MAE', 'lo', 'hi', 'P(PA better)']].sort_values('MAE').round(4).to_string(index=False))
