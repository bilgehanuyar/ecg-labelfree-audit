"""Harmonise ECG sites into a common compact format.

Per site writes data_proc/<site>.npz with
  X100  (N,1000,12) float16  : 10 s at 100 Hz, mV, lead order I,II,III,aVR,aVL,aVF,V1..V6 (centre crop / zero pad)
  Y     (N,6) float32        : labels AF,1dAVb,RBBB,LBBB,SB,ST  (NaN = not annotated at this site)
  rec_id, patient_id (str)
and data_proc/<site>_feats.csv with classical physiological measurements (400 Hz).
Usage: python preprocess.py <site> [part]
"""
from paths import ROOT, DATA
import sys, io, os, ast, glob
import numpy as np, pandas as pd
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(__file__))
import physio_features as pf

OUT = f'{ROOT}/data_proc'
os.makedirs(OUT, exist_ok=True)
COND = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']
STD = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def to100(x400, valid):
    """x400 (T,12) at 400 Hz, valid=(a,b). Return (1000,12) at 100 Hz, centre crop/pad of valid part."""
    x = x400[valid[0]:valid[1]]
    x = resample_poly(x, 1, 4, axis=0)
    n = len(x)
    out = np.zeros((1000, 12), np.float32)
    if n >= 1000:
        s = (n - 1000) // 2
        out[:] = x[s:s + 1000]
    else:
        s = (1000 - n) // 2
        out[s:s + n] = x
    return out.astype(np.float16)


def nonzero_span(x):
    nz = np.where(np.abs(x).sum(1) > 0)[0]
    return (nz[0], nz[-1] + 1) if len(nz) else (0, 0)


def process(records, site, tag):
    """records: iterable of (rec_id, patient_id, sig400 (T,12) mV, labels(6,))"""
    X, Y, R, P, F = [], [], [], [], []
    for i, (rid, pid, s, y) in enumerate(records):
        s = np.nan_to_num(s.astype(np.float64))
        v = nonzero_span(s)
        if v[1] - v[0] < 4 * pf.FS:
            continue
        # cap measurement window to the central 10 s for comparability across sites
        if v[1] - v[0] > 10 * pf.FS:
            c = (v[0] + v[1]) // 2
            v = (c - 5 * pf.FS, c + 5 * pf.FS)
        f = pf.extract(s, valid=v)
        X.append(to100(s, v)); Y.append(y); R.append(str(rid)); P.append(str(pid)); F.append(f)
        if i % 2000 == 0:
            print(site, tag, i, flush=True)
    F = pd.DataFrame(F); F.insert(0, 'rec_id', R); F.insert(1, 'patient_id', P)
    for j, c in enumerate(COND):
        F[c] = np.array(Y)[:, j]
    name = site if tag is None else f'{site}_{tag}'
    np.savez_compressed(f'{OUT}/{name}.npz', X100=np.stack(X), Y=np.array(Y, np.float32), rec_id=np.array(R), patient_id=np.array(P))
    F.to_csv(f'{OUT}/{name}_feats.csv', index=False)
    print('saved', name, len(R))


def isp():
    import wfdb
    D = f'{DATA}/isp/dataset/data/'
    m = pd.read_csv(f'{DATA}/isp/dataset/map_file.csv')
    order = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    code = {'AF': 'AFIB', '1dAVb': '1AVB', 'RBBB': 'CRBBB', 'LBBB': 'CLBBB', 'SB': 'SBRAD', 'ST': 'STACH'}

    def gen():
        for _, row in m.iterrows():
            r = wfdb.rdrecord(D + str(row.ID))
            x = r.p_signal[:, [r.sig_name.index(c) for c in order]] / 1000.0
            from math import gcd
            g = gcd(400, int(r.fs)); x = resample_poly(x, 400 // g, int(r.fs) // g, axis=0)  # 131 records are 1000 Hz
            lab = set(ast.literal_eval(row.unified_decision))
            y = np.array([float(code[c] in lab) for c in COND], np.float32)
            yield row.ID, f'isp{row.ID}', x, y   # no patient id given: one record per ID
    process(gen(), 'isp', None)


def cpsc():
    import pyarrow.parquet as pq
    files = sorted(glob.glob(f'{DATA}/cpsc/PhysioNetChallenge2020_Training_CPSC/dataParquet_filtered/*.parquet'))
    sn = {'AF': 164889003, '1dAVb': 270492004, 'RBBB': 59118001, 'LBBB': 164909002}

    def gen():
        for fn in files:
            t = pq.read_table(fn).to_pandas()
            for _, row in t.iterrows():
                leads = [l.decode() for l in np.load(io.BytesIO(row.leads_name), allow_pickle=True)]
                s = np.load(io.BytesIO(row.signal), allow_pickle=True).astype(np.float64)
                if s.shape[0] == 12 and s.shape[1] != 12:
                    s = s.T
                s = s[:, [leads.index(c) for c in STD]]
                if int(row.fs) != 500:
                    raise ValueError(row.fs)
                s = resample_poly(s, 4, 5, axis=0)
                dx = set(int(v) for v in np.load(io.BytesIO(row.Dx), allow_pickle=True))
                y = np.array([float(sn[c] in dx) if c in sn else np.nan for c in COND], np.float32)
                yield row.noun_id, row.noun_id, s, y
    process(gen(), 'cpsc', None)


def code_order(x):
    # CODE order: DI, DII, DIII, AVL, AVF, AVR, V1..V6  -> STD
    return x[:, [0, 1, 2, 5, 3, 4, 6, 7, 8, 9, 10, 11]]


def codetest():
    import h5py
    f = h5py.File(f'{DATA}/codetest/data/ecg_tracings.hdf5', 'r')['tracings']
    g = pd.read_csv(f'{DATA}/codetest/data/annotations/gold_standard.csv')

    def gen():
        for i in range(len(g)):
            y = np.array([g.loc[i, c] for c in COND], np.float32)
            yield f'ct{i}', f'ct{i}', code_order(np.asarray(f[i])), y
    process(gen(), 'codetest', None)


def code15(part):
    import h5py
    meta = pd.read_csv(f'{DATA}/code15/exams.csv').set_index('exam_id')
    h = h5py.File(f'{DATA}/code15/exams_part{part}.hdf5', 'r')
    ids = h['exam_id'][:]
    tr = h['tracings']

    def gen():
        for i, eid in enumerate(ids):
            if eid not in meta.index:
                continue  # last row is a zero padding placeholder
            row = meta.loc[eid]
            y = np.array([float(row[c]) for c in COND], np.float32)
            yield eid, row.patient_id, code_order(np.asarray(tr[i])), y
    process(gen(), 'code15', f'p{part}')


def pntd_labels(conclusion):
    """Blind text rules on the Portuguese cardiologist conclusion (written before any PNTD result was seen)."""
    t = (conclusion or '').lower()
    t = t.replace('º', '°').replace('1o grau', '1° grau')
    af = 'fibrilação atrial' in t
    avb = ('bloqueio atrioventricular de 1' in t) or ('bav de 1' in t)
    rbbb = ('bloqueio de ramo direito' in t) and ('incompleto' not in t.split('bloqueio de ramo direito')[1][:20])
    lbbb = ('bloqueio de ramo esquerdo' in t) and ('incompleto' not in t.split('bloqueio de ramo esquerdo')[1][:20])
    sb = 'bradicardia sinusal' in t
    st = 'taquicardia sinusal' in t
    return np.array([af, avb, rbbb, lbbb, sb, st], np.float32)


def pntd():
    import zipfile, json
    z = zipfile.ZipFile(f'{DATA}/pntd/pntd.zip')
    meta = pd.read_csv(f'{DATA}/pntd/pntd.csv', sep=';', encoding='latin1').drop_duplicates('uuid').set_index('uuid')
    names = [n for n in z.namelist() if n.endswith('.json') and not n.startswith('__MACOSX')]
    from math import gcd

    def gen():
        for n in names:
            uuid = os.path.basename(n)[:-5]
            if uuid not in meta.index:
                continue
            try:
                d = json.loads(z.read(n))['conteudosExame']
            except Exception:
                continue
            if not d:
                continue
            c = sorted(d, key=lambda q: q.get('numero', 0))[0]
            fs = int(c['taxaAmostragem'])
            L = {l['descricao'].upper(): np.asarray(l['amostra'], np.float64) for l in c['derivacoes']}
            need = ['DI', 'DII', 'DIII', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
            if not all(k in L for k in need):
                continue
            T = min(len(L[k]) for k in need)
            x = np.stack([L[k][:T] for k in need], 1) * float(c.get('sensibilidade', 1.0)) / 1000.0  # sample*sensibilidade = uV (verified across 5 device configs)
            g = gcd(400, fs); x = resample_poly(x, 400 // g, fs // g, axis=0)
            row = meta.loc[uuid]
            yield uuid, str(row.patient_id), x, pntd_labels(row.conclusion if isinstance(row.conclusion, str) else '')
    process(gen(), 'pntd', None)


if __name__ == '__main__':
    site = sys.argv[1]
    if site == 'code15':
        code15(int(sys.argv[2]))
    else:
        globals()[site]()
