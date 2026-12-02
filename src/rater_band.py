"""Inter-rater 'truth band': target-site metrics of the deployed model computed against EACH individual human rater
(CODE-test: 2 cardiologists, cardiology residents, emergency residents, medical students; ISP: up to 7 cardiologists).
Output: results/<out>/rater_band.csv with one row per (model, target, cond, rater)."""
from paths import ROOT, DATA
import sys, os, glob, ast, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import estimators as E
from evaluate import max_f1_threshold, COND

ap = argparse.ArgumentParser(); ap.add_argument('--run', default='v02_models'); ap.add_argument('--out', default='v06_rater_band')
ap.add_argument('--sources', default=None)
a = ap.parse_args()
out = f'{ROOT}/results/{a.out}'; os.makedirs(out, exist_ok=True)
# rater label tables aligned to processed rec ids
raters = {}
ct = f'{DATA}/codetest/data/annotations/'
R_ct = {r: pd.read_csv(ct + f'{r}.csv') for r in ['cardiologist1', 'cardiologist2', 'cardiology_residents', 'emergency_residents', 'medical_students']}
raters['codetest'] = {r: pd.DataFrame({c: v[c].values for c in COND}, index=[f'ct{i}' for i in range(len(v))]) for r, v in R_ct.items()}
m = pd.read_csv(f'{DATA}/isp/dataset/map_file.csv')
code = {'AF': 'AFIB', '1dAVb': '1AVB', 'RBBB': 'CRBBB', 'LBBB': 'CLBBB', 'SB': 'SBRAD', 'ST': 'STACH'}
raters['isp'] = {}
for i in range(1, 8):
    v = m[f'doctor{i}'].map(ast.literal_eval)
    has = v.map(len) > 0
    df = pd.DataFrame({c: np.where(has, v.map(lambda s: float(code[c] in s)), np.nan) for c in COND}, index=m.ID.astype(str))
    raters['isp'][f'doctor{i}'] = df
rows = []
for fn in sorted(glob.glob(f'{ROOT}/results/{a.run}/scores_*.npz')):
    tag = os.path.basename(fn)[7:-4]; src, seed = tag.rsplit('_s', 1)
    if a.sources and src not in a.sources.split(','): continue
    R = np.load(fn, allow_pickle=True)
    for t in raters:
        if f'{t}_logits' not in R.files: continue
        rec = R[f'{t}_rec'].astype(str)
        for j, c in enumerate(COND):
            if np.isnan(R['val_Y'][:, j]).all(): continue
            tau = max_f1_threshold(R['val_logits'][:, j], R['val_Y'][:, j].astype(int))
            z = R[f'{t}_logits'][:, j]
            for rn, df in raters[t].items():
                y = df.reindex(rec)[c].values
                ok = ~np.isnan(y)
                if ok.sum() < 50 or y[ok].sum() < 5: continue
                d = E.true_metrics(z[ok], y[ok].astype(int), tau)
                rows.append(dict(source=src, seed=int(seed), target=t, cond=c, rater=rn, n=int(ok.sum()), npos=int(y[ok].sum()), **d))
pd.DataFrame(rows).to_csv(f'{out}/rater_band.csv', index=False)
print(len(rows), 'rows')
