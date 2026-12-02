from paths import ROOT, DATA
import sys, numpy as np, pandas as pd, wfdb
from scipy.signal import resample_poly
sys.path.insert(0,'src'); import physio_features as pf
D=f'{DATA}/isp/dataset/data/'
v=pd.read_csv('results/v01_feature_validation/isp_features_vs_expert.csv')[['ID','exp_qrs','exp_pr']]
v=v[v.ID%2==1]  # development half (odd IDs)
order=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']
X={}
for rid in v.ID.values:
    r=wfdb.rdrecord(D+str(rid)); X[rid]=resample_poly(r.p_signal[:, [r.sig_name.index(c) for c in order]]/1000.0,4,5,axis=0)
for qf in [0.03,0.05,0.08]:
  for pfr in [0.1,0.2]:
    q=[];p=[]
    for rid in v.ID.values:
        f=pf.extract(X[rid],qrs_frac=qf,p_frac=pfr); q.append(f['qrs_ms']); p.append(f['pr_ms'])
    eq=np.array(q)-v.exp_qrs.values; ep=np.array(p)-v.exp_pr.values
    print(qf,pfr,'QRS bias %.1f MAE %.1f r %.3f'%(np.nanmean(eq),np.nanmean(abs(eq)),pd.Series(q).corr(pd.Series(v.exp_qrs.values))),'PR bias %.1f MAE %.1f r %.3f'%(np.nanmean(ep),np.nanmean(abs(ep)),pd.Series(p).corr(pd.Series(v.exp_pr.values))))
