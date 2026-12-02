"""Site-pair level summary: the most conservative unit. For each (source site -> target site) pair, average absolute errors
over seeds and conditions, then compare methods by pair (sign counts + paired Wilcoxon). Pairs pooled from development
(CPSC-source), confirmatory (CODE-15-source) and the bug-fixed PNTD test; the PNTD pairs are flagged as already inspected."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sets = {'dev': 'results/v07_dev_cpsc', 'confirm': 'results/v08_confirm_code15', 'pntd(inspected,v2.1)': 'results/v10_pntd_v2.1_bugfix'}
rows = []
for nm, p in sets.items():
    d = pd.read_csv(p + '/estimates_long.csv')
    def comp(name, scalar, af):
        x = d[((d.method == scalar) & (d.cond != 'AF')) | ((d.method == af) & (d.cond == 'AF'))].copy(); x['method'] = name; return x
    d = pd.concat([d, comp('PA', 'LPM', 'PA-EM(ci)'), comp('Rule composite', 'Rule-ref(calib)', 'Rule-ref')])
    d = d[d.method.isin(['PA', 'Rule composite', 'CBPE', 'CM-ATC'])]
    g = d.groupby(['source', 'target', 'metric', 'method']).abs_err.mean().unstack('method').reset_index(); g['set'] = nm
    rows.append(g)
G = pd.concat(rows); G.to_csv('results/site_pair_summary.csv', index=False)
for met in ['ppv', 'spec', 'sens', 'prev']:
    x = G[G.metric == met]
    print(f'--- {met}: {len(x)} source->target pairs')
    print(x[['set', 'source', 'target', 'PA', 'Rule composite', 'CBPE', 'CM-ATC']].round(3).to_string(index=False))
    for a, b in [('PA', 'CBPE'), ('PA', 'CM-ATC'), ('Rule composite', 'CBPE'), ('PA', 'Rule composite')]:
        dd = x[a] - x[b]; p = wilcoxon(dd).pvalue if (dd != 0).sum() > 0 else np.nan
        print(f'   {a} better than {b} in {(dd < 0).sum()}/{len(dd)} pairs, Wilcoxon p={p:.3f}')
