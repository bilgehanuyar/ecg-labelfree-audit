"""Site-level (institution-level) inference that does NOT treat the 9 source->target pairs as independent hospitals.

Institutions: CODE (CODE-15 + CODE-test, same Brazilian telehealth network), CPSC (China), ISP, PNTD (Brazil, other provider).
Units: pair-level mean absolute errors (averaged over seeds and conditions) for PA, Rule composite, CBPE, CM-ATC.
Analyses:
 (1) crossed two-way cluster bootstrap: resample source institutions and target institutions independently, keep all
     pairs whose source and target were both drawn (with multiplicity); CI of mean(PA - X) and of mean(Rule - X);
 (2) leave-one-institution-out: drop every pair involving one institution and recompute the mean differences;
 (3) per-institution direction counts.
python site_level_analysis.py  (uses v07 dev, v13 confirmatory v2.2, v13 PNTD v2.2)
"""
import numpy as np, pandas as pd
sets = {'dev': 'results/v07_dev_cpsc', 'confirm': 'results/v13_confirm_v2.2', 'pntd': 'results/v13_pntd_v2.2'}
INST = {'code15': 'CODE', 'codetest': 'CODE', 'cpsc': 'CPSC', 'isp': 'ISP', 'pntd': 'PNTD'}
rows = []
for nm, p in sets.items():
    d = pd.read_csv(p + '/estimates_long.csv')
    def comp(name, scalar, af):
        x = d[((d.method == scalar) & (d.cond != 'AF')) | ((d.method == af) & (d.cond == 'AF'))].copy(); x['method'] = name; return x
    d = pd.concat([d, comp('PA', 'LPM', 'PA-EM(ci)'), comp('Rule', 'Rule-ref(calib)', 'Rule-ref')])
    d = d[d.method.isin(['PA', 'Rule', 'CBPE', 'CM-ATC'])].copy()
    d['abs_err'] = (d.est - d.true).abs()
    g = d.groupby(['source', 'target', 'metric', 'method']).abs_err.mean().unstack('method').reset_index(); g['set'] = nm
    rows.append(g)
G = pd.concat(rows, ignore_index=True)
G['src_i'] = G.source.map(INST); G['tgt_i'] = G.target.map(INST)
G.to_csv('results/site_level_pairs.csv', index=False)
srcs = sorted(G.src_i.unique()); tgts = sorted(G.tgt_i.unique())
rng = np.random.RandomState(11); out = []
for met in ['ppv', 'spec', 'sens', 'prev']:
    x = G[G.metric == met].dropna(subset=['PA', 'Rule', 'CBPE', 'CM-ATC'])
    for a, b in [('PA', 'CBPE'), ('PA', 'CM-ATC'), ('Rule', 'CBPE'), ('Rule', 'CM-ATC'), ('PA', 'Rule')]:
        dd = (x[a] - x[b]).values
        boots = []
        for _ in range(5000):
            S = rng.choice(srcs, len(srcs)); T = rng.choice(tgts, len(tgts))
            w = np.array([(S == s).sum() * (T == t).sum() for s, t in zip(x.src_i, x.tgt_i)], float)
            if w.sum() == 0: continue
            boots.append(np.sum(w * dd) / w.sum())
        boots = np.array(boots)
        lo_out = {}
        for inst in sorted(set(srcs) | set(tgts)):
            keep = (x.src_i != inst) & (x.tgt_i != inst)
            lo_out[inst] = (x[a] - x[b])[keep].mean() if keep.sum() else np.nan
        out.append(dict(metric=met, contrast=f'{a} - {b}', n_pairs=len(dd), mean_diff=dd.mean(),
                        crossed_lo=np.percentile(boots, 2.5), crossed_hi=np.percentile(boots, 97.5),
                        P_negative=float((boots < 0).mean()), pairs_negative=f'{(dd < 0).sum()}/{len(dd)}',
                        **{f'LOO_drop_{k}': v for k, v in lo_out.items()}))
R = pd.DataFrame(out); R.to_csv('results/site_level_analysis.csv', index=False)
pd.set_option('display.width', 250); print(R.round(4).to_string(index=False))
