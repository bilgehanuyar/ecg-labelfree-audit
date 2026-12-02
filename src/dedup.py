"""Find exact duplicate recordings (hash of central 6 s, 0.01 mV rounding) within/among sites and
write data_proc/split_groups.csv: rec_id -> split_group (union of patient id and duplicate links)."""
from paths import ROOT, DATA
import numpy as np, hashlib, collections, pandas as pd, glob, os
P = f'{ROOT}/data_proc/'
rows = []
for f in sorted(glob.glob(P + '*.npz')):
    s = os.path.basename(f)[:-4]; site = s.split('_')[0]
    d = np.load(f)
    X = d['X100']
    for i in range(len(X)):
        h = hashlib.md5(np.round(X[i, 200:800].astype(np.float32), 2).tobytes()).hexdigest()
        rows.append((site, str(d['rec_id'][i]), str(d['patient_id'][i]), h))
D = pd.DataFrame(rows, columns=['site', 'rec_id', 'patient_id', 'h'])
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


def union(a, b):
    parent[find(a)] = find(b)


for s, p, h in zip(D.site, D.patient_id, D.h):
    union('P:' + s + ':' + p, 'H:' + h)
D['split_group'] = [find('P:' + s + ':' + p) for s, p in zip(D.site, D.patient_id)]
D[['site', 'rec_id', 'patient_id', 'split_group', 'h']].to_csv(P + 'split_groups.csv', index=False)
g = D.groupby('h').site.agg(['count', 'nunique'])
print('records', len(D), 'dup hashes', int((g['count'] > 1).sum()), 'cross-site dup hashes', int((g['nunique'] > 1).sum()))
