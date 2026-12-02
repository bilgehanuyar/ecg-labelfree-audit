"""Run all label-free estimators for every (source model, seed, target site, condition).

python evaluate.py --run v02_models --out v03_eval
Target labels are used ONLY to compute the true metrics for scoring the estimators.
"""
from paths import ROOT, DATA
import argparse, os, sys, glob, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
import estimators as E
from train import patient_split

warnings.filterwarnings('ignore')
P = f'{ROOT}/data_proc'
COND = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']
FEATS = {'AF': ['rr_irr', 'rr_cv', 'rr_madsd', 'p_snr', 'p_amp_abs', 'tmpl_corr'],
         '1dAVb': ['pr_ms', 'p_snr', 'hr'],
         'RBBB': ['qrs_ms', 'v1_term', 'i_term', 'v6_term', 'v1_area'],
         'LBBB': ['qrs_ms', 'v1_term', 'v1_area', 'i_area', 'v6_area', 'i_term'],
         'SB': ['hr', 'rr_irr', 'p_snr'], 'ST': ['hr', 'rr_irr', 'p_snr']}
PRIMARY = {'AF': 'rr_irr', '1dAVb': 'pr_ms', 'RBBB': 'qrs_ms', 'LBBB': 'qrs_ms', 'SB': 'hr_neg', 'ST': 'hr'}


# Latent-physiology model config: defining scalar, direction, guideline threshold, grid
# instrument metrology vs expert fiducials (bias of our reading in ms/bpm, robust SD) -- from E0 dev half
METRO = {'hr': (0.0, 2.0), 'pr_ms': (5.0, 11.0), 'qrs_ms': (-10.0, 18.5)}  # v1.2: re-derived after ISP fs fix
_V = pd.read_csv(f'{ROOT}/results/v01_feature_validation/isp_features_vs_expert.csv')
_V = _V[_V.ID % 2 == 1]  # dev half only
ERR = {'pr_ms': (_V.pr_ms - _V.exp_pr).dropna().values, 'qrs_ms': (_V.qrs_ms - _V.exp_qrs).dropna().values}
LPM_CFG = {'SB': ('hr', 'lt', np.arange(25, 200, 1.0)), 'ST': ('hr', 'gt', np.arange(25, 200, 1.0)),
           '1dAVb': ('pr_ms', 'gt', np.arange(60, 420, 2.5)), 'RBBB': ('qrs_ms', 'gt', np.arange(50, 220, 2.5)),
           'LBBB': ('qrs_ms', 'gt', np.arange(50, 220, 2.5))}
# reporting-guideline thresholds (external knowledge, NOT estimated from target labels)
# Brazilian SBC ECG guideline: sinus bradycardia < 50 bpm (CODE sites); AHA/ESC elsewhere: < 60 bpm.
GUIDE = {'SB': {'code15': 50, 'codetest': 50, 'pntd': 50, 'default': 60}, 'ST': {'default': 100}, '1dAVb': {'default': 200},
         'RBBB': {'default': 120}, 'LBBB': {'default': 120}}


# v2.2: inclusive thresholds. SBC 2022 (Brazilian sites) defines sinus tachycardia as HR >= 100 bpm; the code compares u > theta,
# so an inclusive bound is implemented as theta - 1e-6 (makes HR exactly 100.0 count as tachycardia at Brazilian sites).
INCLUSIVE = {'ST': {'code15', 'codetest', 'pntd'}}


def guide(c, site):
    g = GUIDE[c]; v = g.get(site, g['default'])
    return v - 1e-6 if site in INCLUSIVE.get(c, set()) else v


def morph(df, c):
    if c == 'RBBB': return (df.v1_term > 0).values.astype(float)
    if c == 'LBBB': return ((df.v1_term < 0) & (df.i_term > 0)).values.astype(float)
    return None


def lpm_source_calib(v, y, side, grid, eps=0.05):
    """Fit the instrument model on the LABELLED source: y = 1(u>theta) (or <), m = u + N(0,sigma^2) (+eps outliers),
    u ~ w (free). Profile likelihood over (theta, sigma) with EM for w. Accounts for class imbalance (unlike probit)."""
    ok = ~np.isnan(v); v, y = v[ok], y[ok].astype(int)
    rng = grid[-1] - grid[0]
    best = (-np.inf, None, None)
    for sig in [2, 4, 6, 8, 10, 12, 15, 20, 25, 30]:
        if sig > rng / 8: continue
        lm = np.log((1 - eps) * np.exp(-0.5 * ((v[:, None] - grid[None, :]) / sig) ** 2) / (sig * 2.5066) + eps / rng + 1e-300)
        for th in np.quantile(v, np.linspace(0.3, 0.995, 60)):
            ind = (grid > th) if side == 'gt' else (grid < th)
            allow = np.where(y[:, None] == 1, ind[None, :], ~ind[None, :])
            w = np.ones(len(grid)) / len(grid)
            for _ in range(60):
                a = np.where(allow, lm + np.log(w + 1e-300), -np.inf)
                mx = a.max(1, keepdims=True); mx[~np.isfinite(mx)] = 0
                P = np.exp(a - mx); s_ = P.sum(1, keepdims=True); P = P / np.maximum(s_, 1e-300)
                w = P.mean(0) + 1e-12; w /= w.sum()
            a = np.where(allow, lm + np.log(w), -np.inf); mx = a.max(1)
            ll = np.sum(mx + np.log(np.exp(a - mx[:, None]).sum(1) + 1e-300))
            if ll > best[0]: best = (ll, th, sig)
    return best[1], float(best[2])


def probit_calib(v, y, side):
    """Fit P(y=1|v) = Phi(sgn*(v-theta)/sigma) on the source -> (theta_s, sigma)."""
    from scipy.optimize import minimize
    from scipy.stats import norm as N
    ok = ~np.isnan(v); v, y = v[ok], y[ok]
    sg = 1 if side == 'gt' else -1
    def nll(p):
        q = np.clip(N.cdf(sg * (v - p[0]) / np.exp(p[1])), 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
    p0 = [np.median(v[y == 1]) if y.sum() else np.median(v), np.log(np.std(v) / 3 + 1e-3)]
    r = minimize(nll, p0, method='Nelder-Mead')
    return r.x[0], float(np.exp(r.x[1]))


def rule(df, c):
    if c == 'AF': return (df.rr_irr > 0.5).values
    if c == '1dAVb': return (df.pr_ms > 200).values
    if c == 'RBBB': return ((df.qrs_ms >= 120) & (df.v1_term > 0)).values
    if c == 'LBBB': return ((df.qrs_ms >= 120) & (df.v1_term < 0) & (df.i_term > 0)).values
    if c == 'SB': return ((df.hr < 60) & (df.rr_irr < 0.5)).values
    if c == 'ST': return ((df.hr > 100) & (df.rr_irr < 0.5)).values


def feats(site):
    if site == 'code15':
        d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{P}/code15_p*_feats.csv'))])
    else:
        d = pd.read_csv(f'{P}/{site}_feats.csv')
    d['p_amp_abs'] = d.p_amp.abs(); d['hr_neg'] = -d.hr
    return d.reset_index(drop=True)


class Instrument:
    """Low-capacity logistic model on physical-unit measurements, fit on the SOURCE TRAIN split only."""
    def __init__(self, c, kind='lr'):
        self.c, self.kind = c, kind

    def fit(self, df, y):
        if self.kind == 'primary':
            return self
        X = df[FEATS[self.c]].values.astype(float)
        self.med = np.nanmedian(X, 0); X = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.lr = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit((X - self.mu) / self.sd, y)
        return self

    def __call__(self, df):
        if self.kind == 'primary':
            v = df[PRIMARY[self.c]].values.astype(float)
            return np.where(np.isnan(v), np.nanmedian(v), v)
        X = df[FEATS[self.c]].values.astype(float); X = np.where(np.isnan(X), self.med, X)
        return self.lr.decision_function(np.clip((X - self.mu) / self.sd, -6, 6))


def max_f1_threshold(z, y):
    o = np.sort(np.unique(z))
    cand = np.quantile(z, np.linspace(0.5, 0.999, 300))
    best, bt = -1, 0
    for t in cand:
        p = z > t; tp = (p & (y == 1)).sum(); f1 = 2 * tp / max(p.sum() + (y == 1).sum(), 1)
        if f1 > best: best, bt = f1, t
    return bt


METHODS = {
    'Source': E.est_source, 'BBSE': E.est_bbse, 'LS-EM': E.est_ls_em, 'CBPE': E.est_cbpe,
    'CM-ATC': E.est_cm_atc, 'CM-DoC': E.est_cm_doc, 'Mix-z': E.est_mixture_z, 'Instr-prev': E.est_m_only_em,
    'PA-EM(ci)': lambda *a: E.est_pa_em(*a, dependence='ci'),
    'PA-EM(copula)': lambda *a: E.est_pa_em(*a, dependence='copula'),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', default='v02_models'); ap.add_argument('--out', default='v03_eval')
    ap.add_argument('--instrument', default='lr'); ap.add_argument('--min_pos', type=int, default=15)
    ap.add_argument('--methods', default='all'); ap.add_argument('--min_state', type=int, default=10); ap.add_argument('--sources', default=None); ap.add_argument('--max_target', type=int, default=15000); ap.add_argument('--targets', default=None); ap.add_argument('--conds', default=None)
    a = ap.parse_args()
    out = f'{ROOT}/results/{a.out}'; os.makedirs(out, exist_ok=True)
    meths = METHODS if a.methods == 'all' else {k: METHODS[k] for k in a.methods.split(',')}
    rows = []; FC = {}
    for fn in sorted(glob.glob(f'{ROOT}/results/{a.run}/scores_*.npz')):
        tag = os.path.basename(fn)[7:-4]; src, seed = tag.rsplit('_s', 1)
        if a.sources and src not in a.sources.split(','): continue
        R = np.load(fn, allow_pickle=True)
        if src not in FC: FC[src] = feats(src)
        Fs = FC[src].set_index(FC[src].rec_id.astype(str))
        tr, va = patient_split(FC[src].patient_id.astype(str).values, site=src)
        Ftr = FC[src][tr]
        Fva = Fs.loc[R['val_rec'].astype(str)].reset_index(drop=True)
        targets = [k[:-7] for k in R.files if k.endswith('_logits') and k != 'val_logits']
        ann = [j for j, c in enumerate(COND) if not np.isnan(R['val_Y'][:, j]).all()]
        insts = {}
        for j in ann:
            c = COND[j]; ytr = Ftr[c].values; ok_tr = ~np.isnan(ytr)
            insts[c] = Instrument(c, a.instrument).fit(Ftr[ok_tr], ytr[ok_tr].astype(int))
        Ms = np.stack([insts[COND[j]](Fva) for j in ann], 1)
        Yv = R['val_Y'][:, ann].astype(int)
        codes = Yv @ (2 ** np.arange(len(ann)))
        vc = pd.Series(codes).value_counts(); rare = vc[vc < a.min_state].index
        Ss = np.where(np.isin(codes, rare), -1, codes)
        for t in targets:
            if a.targets and t not in a.targets.split(','): continue
            if t not in FC: FC[t] = feats(t)
            Ft = FC[t].set_index(FC[t].rec_id.astype(str)).loc[R[f'{t}_rec'].astype(str)].reset_index(drop=True)
            sub = np.arange(len(Ft))
            if len(sub) > a.max_target:  # fixed random subsample of very large targets (CODE-15) for CPU budget
                sub = np.sort(np.random.RandomState(7).choice(len(sub), a.max_target, replace=False))
            Ft = Ft.iloc[sub].reset_index(drop=True)
            Mt = np.stack([insts[COND[j]](Ft) for j in ann], 1)
            states, pi_t, _ = E.joint_state_prior(Ms, Ss, Mt)
            for jj, j in enumerate(ann):
                c = COND[j]
                if a.conds and c not in a.conds.split(','): continue
                yt = R[f'{t}_Y'][sub, j]
                if np.isnan(yt).all() or np.nansum(yt) < a.min_pos:
                    continue
                okt = ~np.isnan(yt)
                zs, ys = R['val_logits'][:, j], Yv[:, jj]
                ms = Ms[:, jj]; zt, mt = R[f'{t}_logits'][sub][okt, j], Mt[okt, jj]
                yt_ = yt[okt].astype(int)
                tau = max_f1_threshold(zs, ys)
                truth = E.true_metrics(zt, yt_, tau)
                base = dict(source=src, seed=int(seed), target=t, cond=c, n_t=int(okt.sum()), npos_t=int(yt_.sum()),
                            n_s=int(len(ys)), npos_s=int(ys.sum()))
                ests = {}
                for mname, f in meths.items():
                    try:
                        ests[mname] = f(zs, ys, ms, zt, mt, tau)
                    except Exception as e:
                        print('ERR', mname, tag, t, c, e); ests[mname] = {k: np.nan for k in E.KEYS}
                # composition-corrected anchors (joint latent states)
                lk = E.composition_corrected_lk(ms, ys, Ss, states, pi_t, mt)
                for dep in ('ci', 'copula'):
                    try:
                        ests[f'PA-EM-joint({dep})'] = E.est_pa_em(zs, ys, ms, zt, mt, tau, dependence=dep, lk=lk)
                    except Exception as e:
                        print('ERR joint', e); ests[f'PA-EM-joint({dep})'] = {k: np.nan for k in E.KEYS}
                pos_frac = np.array([ys[Ss == s].mean() for s in states])
                pj = float(np.sum(pi_t * pos_frac)); src_m = E.true_metrics(zs, ys, tau)
                d = E._fill(pj, src_m['sens'], src_m['spec']); d['auroc'] = src_m['auroc']; ests['Joint-prev'] = d
                if c in LPM_CFG:
                    var, side, grid = LPM_CFG[c]
                    mo_s = morph(Ftr, c); ytr_c = Ftr[c].values
                    sel = ~np.isnan(ytr_c) & ((mo_s > 0) if mo_s is not None else True)
                    # knowledge-anchored: guideline threshold + instrument metrology (ISP expert fiducials, E0)
                    th_t = guide(c, t) + METRO[var][0]; sig = METRO[var][1]; th_s = guide(c, src) + METRO[var][0]
                    mo_t = morph(Ft[okt], c); vt = Ft[var].values[okt]
                    inc = (side == 'gt')
                    for nm, th in (('LPM', th_t), ('LPM(src-def)', th_s)):
                        try:
                            ests[nm] = E.est_lpm(zt, vt, tau, grid, th, side, sig, increasing=inc, morph=mo_t)
                        except Exception as e:
                            print('ERR lpm', e); ests[nm] = {k: np.nan for k in E.KEYS}
                    if var in ERR:  # exploratory (post-freeze): empirical metrology error density
                        try:
                            ests['LPM(emp-err)*'] = E.est_lpm(zt, vt, tau, grid, guide(c, t), side, sig, increasing=inc,
                                                              morph=mo_t, err_samples=ERR[var])
                        except Exception as e:
                            print('ERR lpm-emp', e); ests['LPM(emp-err)*'] = {k: np.nan for k in E.KEYS}
                    if c in ('SB', 'ST'):  # v2.2 sensitivity analysis: grid-cell-fraction boundary (insensitive to > vs >=)
                        try:
                            ests['LPM(cell)'] = E.est_lpm(zt, vt, tau, grid, th_t, side, sig, increasing=inc, morph=mo_t, cell=True)
                        except Exception as ex:
                            print('ERR lpm-cell', ex); ests['LPM(cell)'] = {k: np.nan for k in E.KEYS}
                    yg = (vt > th_t) if side == 'gt' else (vt < th_t)
                    if mo_t is not None: yg = yg & (mo_t > 0)
                    ests['Rule-ref(calib)'] = E.true_metrics(zt, yg.astype(int), tau) if 0 < yg.sum() < len(yg) else {k: np.nan for k in E.KEYS}
                    base['lpm_theta_s'] = th_s; base['lpm_sigma'] = sig
                yr_t = rule(Ft[okt], c)
                ests['Rule-ref'] = E.true_metrics(zt, yr_t.astype(int), tau) if 0 < yr_t.sum() < len(yr_t) else {k: np.nan for k in E.KEYS}
                for mname, d in ests.items():
                    for k in E.KEYS:
                        rows.append({**base, 'method': mname, 'metric': k, 'est': d.get(k, np.nan), 'true': truth[k]})
                print(tag, t, c, 'npos', yt_.sum(), 'true sens %.3f spec %.3f ppv %.3f prev %.3f' % (truth['sens'], truth['spec'], truth['ppv'], truth['prev']), flush=True)
    df = pd.DataFrame(rows); df['abs_err'] = (df.est - df.true).abs()
    df.to_csv(f'{out}/estimates_long.csv', index=False)
    summ = df.groupby(['method', 'metric']).abs_err.mean().unstack().round(4)
    print(summ); summ.to_csv(f'{out}/mae_summary.csv')


if __name__ == '__main__':
    main()
