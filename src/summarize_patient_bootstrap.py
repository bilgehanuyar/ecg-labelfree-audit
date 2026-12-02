"""Summarise patient-level bootstrap replicates (results/v11_patient_bootstrap/boot_*.csv)."""
from paths import ROOT, DATA
import glob, numpy as np, pandas as pd
fs = sorted(glob.glob(f'{ROOT}/results/v11_patient_bootstrap/boot_0*.csv'))
D = pd.concat([pd.read_csv(f) for f in fs])
# amendment v2.2: replicates 0-49 were run with ST > 100; their ST rows are replaced by the v2.2 re-run (same resamples)
st = sorted(glob.glob(f'{ROOT}/results/v11_patient_bootstrap/bootST_v2.2_*.csv'))
if st:
    S = pd.concat([pd.read_csv(f) for f in st])
    D = pd.concat([D[~((D.cond == 'ST') & D.b.isin(S.b.unique()))], S])
D['ae'] = (D.est - D.true).abs()
print('replicates', D.b.nunique())
D['scope'] = np.where(D.cond == 'AF', 'AF', 'scalar')
rows = []
for met in ['ppv', 'spec', 'sens', 'prev']:
    x = D[D.metric == met]
    # composite rule control: Rule-ref(calib) for scalar, Rule-ref for AF
    rc = x[((x.method == 'Rule-ref(calib)') & (x.scope == 'scalar')) | ((x.method == 'Rule-ref') & (x.scope == 'AF'))].copy(); rc['method'] = 'Rule composite'
    x = pd.concat([x[x.method.isin(['PA', 'CBPE', 'CM-ATC'])], rc])
    # per replicate: mean AE over problems present for all 4 methods
    p = x.pivot_table(index=['b', 'source', 'seed', 'cond'], columns='method', values='ae').dropna()
    m = p.groupby('b').mean()
    for meth in m.columns:
        r = dict(metric=met, method=meth, mean=m[meth].mean(), lo=m[meth].quantile(.025), hi=m[meth].quantile(.975))
        if meth != 'PA':
            dd = m['PA'] - m[meth]
            r.update(diff_PA_minus=dd.mean(), diff_lo=dd.quantile(.025), diff_hi=dd.quantile(.975), P_PA_better=float((dd < 0).mean()))
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{ROOT}/results/v11_patient_bootstrap/summary.csv', index=False)
pd.set_option('display.width', 200); print(R.round(4).to_string(index=False))
