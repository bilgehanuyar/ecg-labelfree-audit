"""PA composite vs the matched simple control 'Rule composite' (same knowledge: guideline threshold + metrology bias;
Rule-ref(calib) for scalar-defined conditions, naive Rule-ref for AF) and vs CBPE / CM-ATC.
Cluster bootstrap over (source site, condition). python rule_control_analysis.py <estimates_long.csv>"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])
def comp(name, scalar, af):
    x = d[((d.method == scalar) & (d.cond != 'AF')) | ((d.method == af) & (d.cond == 'AF'))].copy(); x['method'] = name; return x
d = pd.concat([d, comp('PA', 'LPM', 'PA-EM(ci)'), comp('Rule composite', 'Rule-ref(calib)', 'Rule-ref')])
key = ['source', 'seed', 'target', 'cond']; M = ['PA', 'Rule composite', 'CBPE', 'CM-ATC']
rng = np.random.RandomState(0); out = []
for scope, sub in [('all 6 conditions', d), ('scalar-defined (5)', d[d.cond != 'AF']), ('AF only', d[d.cond == 'AF'])]:
    for met in ['ppv', 'spec', 'sens', 'prev']:
        x = sub[(sub.metric == met) & sub.method.isin(M)].pivot_table(index=key, columns='method', values='abs_err')[M].dropna()
        if len(x) < 3: continue
        cl = np.array([f'{i[0]}|{i[3]}' for i in x.index]); G = [np.where(cl == u)[0] for u in np.unique(cl)]
        B = np.array([x.iloc[np.concatenate([G[i] for i in rng.randint(len(G), size=len(G))])].mean().values for _ in range(2000)])
        for j, m in enumerate(M):
            out.append(dict(scope=scope, metric=met, method=m, n=len(x), clusters=len(G), MAE=x[m].mean(),
                            lo=np.percentile(B[:, j], 2.5), hi=np.percentile(B[:, j], 97.5),
                            P_PA_better=np.nan if m == 'PA' else float((B[:, 0] < B[:, j]).mean())))
R = pd.DataFrame(out); R.to_csv(sys.argv[1].replace('estimates_long.csv', 'rule_control_analysis.csv'), index=False)
pd.set_option('display.width', 200); print(R.round(4).to_string(index=False))
