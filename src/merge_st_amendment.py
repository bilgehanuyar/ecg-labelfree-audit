"""Amendment v2.2: build v13 estimate tables = v10 (PNTD v2.1) / v08 (confirmatory) with ST rows replaced by the v2.2 ST-only
re-runs (inclusive >=100 bpm at Brazilian sites). Reports the ST impact."""
import pandas as pd, numpy as np
k = ['source', 'seed', 'target', 'cond', 'method', 'metric']
for old, st, new in [('v10_pntd_v2.1_bugfix', 'v12_ST_v2.2_pntd', 'v13_pntd_v2.2'), ('v08_confirm_code15', 'v12_ST_v2.2_confirm', 'v13_confirm_v2.2')]:
    O = pd.read_csv(f'results/{old}/estimates_long.csv'); S = pd.read_csv(f'results/{st}/estimates_long.csv')
    N = pd.concat([O[O.cond != 'ST'], S[O.columns.intersection(S.columns)]], ignore_index=True)
    import os; os.makedirs(f'results/{new}', exist_ok=True); N.to_csv(f'results/{new}/estimates_long.csv', index=False)
    m = O[O.cond == 'ST'].merge(S, on=k, suffixes=('_old', '_new'))
    ch = m[(m.est_old - m.est_new).abs() > 1e-12]
    print(f'== {old} -> {new}: ST rows {len(m)}, changed {len(ch)}; truth identical {np.allclose(m.true_old, m.true_new, equal_nan=True)}')
    if len(ch):
        g = ch.assign(ae_old=(ch.est_old - ch.true_old).abs(), ae_new=(ch.est_new - ch.true_new).abs()).groupby(['method', 'metric'])[['ae_old', 'ae_new']].mean()
        print(g.round(4).to_string())
