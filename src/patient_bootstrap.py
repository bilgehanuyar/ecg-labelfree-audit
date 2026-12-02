"""Patient-level bootstrap of the PNTD evaluation (amendment v2.1 analysis of uncertainty).

Each replicate resamples PNTD PATIENTS with replacement (all records of a sampled patient enter together) and applies the
SAME resample to every (model, condition) problem, so that the dependence created by evaluating 9 models and 6 conditions
on the same target records is preserved. Both the truth and every estimate are recomputed on each replicate.
Methods: PA (LPM for scalar-defined conditions, PA-EM(ci) for AF), CBPE, CM-ATC, Rule-ref, Rule-ref(calib).
Model-level uncertainty (training randomness) is represented only by the 3 seeds per source (not resampled here).
python patient_bootstrap.py --B 200 --out v11_patient_bootstrap
"""
from paths import ROOT, DATA
import os, sys, glob, argparse, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import estimators as E
from evaluate import (feats, Instrument, COND, LPM_CFG, METRO, guide, morph, rule, max_f1_threshold)
from train import patient_split

ap = argparse.ArgumentParser(); ap.add_argument('--B', type=int, default=200); ap.add_argument('--out', default='v11_patient_bootstrap')
ap.add_argument('--start', type=int, default=0); ap.add_argument('--conds', default=None); ap.add_argument('--prefix', default='boot')
a = ap.parse_args()
out = f'{ROOT}/results/{a.out}'; os.makedirs(out, exist_ok=True)
T = 'pntd'
Ft_all = feats(T); Ft_all.index = Ft_all.rec_id.astype(str)
P = []
for fn in sorted(glob.glob(f'{ROOT}/results/v02_models/scores_*.npz')):
    tag = os.path.basename(fn)[7:-4]; src, seed = tag.rsplit('_s', 1)
    R = np.load(fn, allow_pickle=True)
    Fsrc = feats(src); Fs = Fsrc.set_index(Fsrc.rec_id.astype(str))
    tr, va = patient_split(Fsrc.patient_id.astype(str).values, site=src)
    Ftr = Fsrc[tr]; Fva = Fs.loc[R['val_rec'].astype(str)].reset_index(drop=True)
    Ft = Ft_all.loc[R[f'{T}_rec'].astype(str)].reset_index(drop=True)
    for j, c in enumerate(COND):
        if a.conds and c not in a.conds.split(','): continue
        if np.isnan(R['val_Y'][:, j]).all(): continue
        yt = R[f'{T}_Y'][:, j]
        if np.isnan(yt).all() or np.nansum(yt) < 15: continue
        zs, ys = R['val_logits'][:, j], R['val_Y'][:, j].astype(int)
        tau = max_f1_threshold(zs, ys)
        p = dict(source=src, seed=int(seed), cond=c, zs=zs, ys=ys, tau=tau, zt=R[f'{T}_logits'][:, j], yt=yt.astype(int),
                 rule=rule(Ft, c).astype(int))
        if c == 'AF':
            ytr = Ftr[c].values; ok = ~np.isnan(ytr)
            inst = Instrument(c).fit(Ftr[ok], ytr[ok].astype(int)); p['ms'] = inst(Fva); p['mt'] = inst(Ft)
        else:
            var, side, grid = LPM_CFG[c]
            p.update(var=var, side=side, grid=grid, th=guide(c, T) + METRO[var][0], sig=METRO[var][1],
                     vt=Ft[var].values.astype(float), mo=morph(Ft, c))
            yg = (p['vt'] > p['th']) if side == 'gt' else (p['vt'] < p['th'])
            if p['mo'] is not None: yg = yg & (p['mo'] > 0)
            p['rule_calib'] = yg.astype(int)
            _, _, st = E.est_lpm(p['zt'], p['vt'], tau, grid, p['th'], side, p['sig'], increasing=(side == 'gt'), morph=p['mo'], return_r=True)
            p['init'] = st
        P.append(p)
print('problems', len(P), flush=True)
pid = Ft_all.loc[np.load(sorted(glob.glob(f'{ROOT}/results/v02_models/scores_*.npz'))[0], allow_pickle=True)[f'{T}_rec'].astype(str)].patient_id.astype(str).values
up, inv = np.unique(pid, return_inverse=True)
members = pd.Series(np.arange(len(pid))).groupby(inv).apply(np.array).values


def run(idx, full=False):
    rows = []
    for p in P:
        zt, yt = p['zt'][idx], p['yt'][idx]; tau = p['tau']
        if yt.sum() < 2: continue
        tru = E.true_metrics(zt, yt, tau); est = {}
        est['CBPE'] = E.est_cbpe(p['zs'], p['ys'], None, zt, None, tau)
        est['CM-ATC'] = E.est_cm_atc(p['zs'], p['ys'], None, zt, None, tau)
        r = p['rule'][idx]
        est['Rule-ref'] = E.true_metrics(zt, r, tau) if 0 < r.sum() < len(r) else None
        if p['cond'] == 'AF':
            est['PA'] = E.est_pa_em(p['zs'], p['ys'], p['ms'], zt, p['mt'][idx], tau, dependence='ci')
        else:
            mo = None if p['mo'] is None else p['mo'][idx]
            est['PA'] = E.est_lpm(zt, p['vt'][idx], tau, p['grid'], p['th'], p['side'], p['sig'], increasing=(p['side'] == 'gt'),
                                  morph=mo, init=None if full else p['init'], iters=200 if full else 30)
            rc = p['rule_calib'][idx]
            est['Rule-ref(calib)'] = E.true_metrics(zt, rc, tau) if 0 < rc.sum() < len(rc) else None
        for m, d in est.items():
            if d is None: continue
            for k in ['ppv', 'spec', 'sens', 'prev']:
                rows.append(dict(source=p['source'], seed=p['seed'], cond=p['cond'], method=m, metric=k, est=d[k], true=tru[k]))
    return pd.DataFrame(rows)


rng = np.random.RandomState(2027)
for b in range(a.start, a.B):
    rng = np.random.RandomState(2027 + b)
    t0 = time.time()
    sel = rng.randint(len(members), size=len(members)); idx = np.concatenate(members[sel])
    df = run(idx); df['b'] = b
    df.to_csv(f'{out}/{a.prefix}_{b:04d}.csv', index=False)  # one file per replicate -> resumable
    print('replicate', b, 'sec %.1f' % (time.time() - t0), flush=True)
