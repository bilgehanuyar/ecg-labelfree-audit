from paths import ROOT, DATA
import sys, numpy as np, pandas as pd, wfdb, time
from scipy.signal import resample_poly
sys.path.insert(0,'src'); import physio_features as pf
D=f'{DATA}/isp/dataset/data/'
m=pd.read_csv(f'{DATA}/isp/dataset/map_file.csv'); m=m[m.segmented]
order=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']
rows=[]; t=time.time()
for rid in m.ID.values:
    r=wfdb.rdrecord(D+str(rid)); x=r.p_signal[:, [r.sig_name.index(c) for c in order]]/1000.0
    from math import gcd; g=gcd(400,int(r.fs)); x=resample_poly(x,400//g,int(r.fs)//g,axis=0); k=1000.0/r.fs
    f=pf.extract(x)
    a=wfdb.rdann(D+str(rid),'ii'); s=a.symbol; smp=a.sample
    qrs=[];pr=[]
    for i,c in enumerate(s):
        if c=='N' and i>0 and i+1<len(s) and s[i-1]=='(' and s[i+1]==')':
            qrs.append((smp[i+1]-smp[i-1])*k)
            # preceding P onset
            for j in range(i-2,max(-1,i-6),-1):
                if s[j]=='p' and j>0 and s[j-1]=='(':
                    pr.append((smp[i-1]-smp[j-1])*k); break
    f['ID']=rid; f['exp_qrs']=np.median(qrs) if qrs else np.nan; f['exp_pr']=np.median(pr) if pr else np.nan
    rows.append(f)
print('sec/rec',(time.time()-t)/len(rows))
d=pd.DataFrame(rows); d.to_csv('results/v01_feature_validation/isp_features_vs_expert.csv',index=False)
for a,b in [('qrs_ms','exp_qrs'),('pr_ms','exp_pr')]:
    ok=d[[a,b]].dropna(); e=ok[a]-ok[b]
    print(a,'n',len(ok),'bias',e.mean().round(1),'MAE',e.abs().mean().round(1),'medAE',e.abs().median().round(1),'r',np.corrcoef(ok[a],ok[b])[0,1].round(3))
