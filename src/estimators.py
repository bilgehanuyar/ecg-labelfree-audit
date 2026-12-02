"""Label-free estimators of a deployed binary classifier's target-site performance.

Inputs (per condition):
  source validation: z_s (logits), y_s (0/1), m_s (instrument score)
  target (unlabelled): z_t, m_t
  tau: decision threshold on z fixed at the source.
Each estimator returns dict(prev, sens, spec, ppv, npv, auroc) (NaN where not provided).
"""
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

KEYS = ['prev', 'sens', 'spec', 'ppv', 'npv', 'auroc']


def _fill(prev, sens, spec):
    prev, sens, spec = [float(np.clip(v, 1e-6, 1 - 1e-6)) for v in (prev, sens, spec)]
    ppv = prev * sens / (prev * sens + (1 - prev) * (1 - spec))
    npv = (1 - prev) * spec / ((1 - prev) * spec + prev * (1 - sens))
    return dict(prev=prev, sens=sens, spec=spec, ppv=ppv, npv=npv)


def true_metrics(z, y, tau):
    from sklearn.metrics import roc_auc_score
    yhat = z > tau
    d = _fill(y.mean(), (yhat & (y == 1)).sum() / max(1, (y == 1).sum()), (~yhat & (y == 0)).sum() / max(1, (y == 0).sum()))
    d['ppv'] = (yhat & (y == 1)).sum() / max(1, yhat.sum())
    d['npv'] = (~yhat & (y == 0)).sum() / max(1, (~yhat).sum())
    d['auroc'] = roc_auc_score(y, z) if 0 < y.sum() < len(y) else np.nan
    return d


def soft_metrics(z, r, tau):
    """Metrics implied by posterior positive-probabilities r_i on the target."""
    yhat = z > tau
    prev = r.mean()
    sens = (r * yhat).sum() / max(r.sum(), 1e-9)
    spec = ((1 - r) * ~yhat).sum() / max((1 - r).sum(), 1e-9)
    d = _fill(prev, sens, spec)
    d['auroc'] = soft_auroc(z, r)
    return d


def soft_auroc(z, r):
    # P(z_pos > z_neg) with soft labels, O(n log n) via ranks
    o = np.argsort(z); z, r = z[o], r[o]
    rk = rankdata(z)  # average ranks for ties
    w1, w0 = r, 1 - r
    # sum over i of w1_i * (weighted count of negatives with lower z + 0.5 ties)
    cw0 = np.cumsum(w0) - w0  # negatives strictly before (ties handled approx)
    num = np.sum(w1 * cw0) - np.sum(w1 * w0) * 0  # exclude self pairing (already excluded)
    den = w1.sum() * w0.sum() - np.sum(w1 * w0)
    return float(num / max(den, 1e-9))


class Platt:
    def fit(self, z, y):
        self.lr = LogisticRegression(C=1e4).fit(z[:, None], y); return self

    def __call__(self, z):
        return self.lr.predict_proba(z[:, None])[:, 1]


# ---------------------------------------------------------------- baselines
def est_source(zs, ys, ms, zt, mt, tau):
    d = true_metrics(zs, ys, tau)
    return d


def est_cbpe(zs, ys, ms, zt, mt, tau):
    p = Platt().fit(zs, ys)(zt)
    return soft_metrics(zt, p, tau)


def _cm_counts(prev_pos_rate, ppv, npv, n):
    npos = prev_pos_rate * n; nneg = n - npos
    tp = npos * ppv; fp = npos - tp; tn = nneg * npv; fn = nneg - tn
    prev = (tp + fn) / n
    sens = tp / max(tp + fn, 1e-9); spec = tn / max(tn + fp, 1e-9)
    d = _fill(prev, sens, spec); d['ppv'] = float(ppv); d['npv'] = float(npv); d['auroc'] = np.nan
    return d


def est_cm_atc(zs, ys, ms, zt, mt, tau):
    """Flühmann et al. 2025 CM-ATC: ATC thresholds learned separately for predicted pos / neg."""
    cal = Platt().fit(zs, ys); ps, pt = cal(zs), cal(zt)
    out = []
    for sel_s, sel_t, conf_s, conf_t, correct in [
        (zs > tau, zt > tau, ps, pt, ys == 1),
        (zs <= tau, zt <= tau, 1 - ps, 1 - pt, ys == 0)]:
        cs = conf_s[sel_s]; acc = correct[sel_s].mean() if sel_s.sum() else 0.5
        # threshold t such that frac(conf > t) == acc on source
        t = np.quantile(cs, 1 - acc) if len(cs) else 0.5
        out.append((conf_t[sel_t] > t).mean() if sel_t.sum() else acc)
    return _cm_counts((zt > tau).mean(), out[0], out[1], len(zt))


def est_cm_doc(zs, ys, ms, zt, mt, tau):
    cal = Platt().fit(zs, ys); ps, pt = cal(zs), cal(zt)
    res = []
    for sel_s, sel_t, cs, ct, correct in [
        (zs > tau, zt > tau, ps, pt, ys == 1), (zs <= tau, zt <= tau, 1 - ps, 1 - pt, ys == 0)]:
        acc = correct[sel_s].mean() if sel_s.sum() else 0.5
        dc = (cs[sel_s].mean() if sel_s.sum() else 0) - (ct[sel_t].mean() if sel_t.sum() else 0)
        res.append(np.clip(acc - dc, 0, 1))
    return _cm_counts((zt > tau).mean(), res[0], res[1], len(zt))


def est_ls_em(zs, ys, ms, zt, mt, tau, iters=200):
    """Saerens et al. 2002 EM prior adaptation on calibrated scores; sens/spec assumed invariant
    (pure prevalence shift, as in Godau et al. 2023). AUROC = source AUROC."""
    cal = Platt().fit(zs, ys); p = np.clip(cal(zt), 1e-6, 1 - 1e-6)
    pi_s = ys.mean(); pi = pi_s
    for _ in range(iters):
        r = pi / pi_s * p / (pi / pi_s * p + (1 - pi) / (1 - pi_s) * (1 - p)); pi_new = r.mean()
        if abs(pi_new - pi) < 1e-7:
            break
        pi = pi_new
    src = true_metrics(zs, ys, tau)
    d = _fill(pi, src['sens'], src['spec']); d['auroc'] = src['auroc']
    return d


def est_bbse(zs, ys, ms, zt, mt, tau):
    src = true_metrics(zs, ys, tau)
    q = (zt > tau).mean(); tpr, fpr = src['sens'], 1 - src['spec']
    pi = np.clip((q - fpr) / max(tpr - fpr, 1e-6), 0, 1)
    d = _fill(pi, tpr, 1 - fpr); d['auroc'] = src['auroc']
    return d


def est_rule_reference(zs, ys, ms, zt, mt, tau, m_thr=None):
    """'Silver standard': use the physiological instrument decision (m > m_thr) as if it were the label."""
    yr = (mt > m_thr).astype(int)
    if yr.sum() == 0 or yr.sum() == len(yr):
        return {k: np.nan for k in KEYS}
    return true_metrics(zt, yr, tau)


# ---------------------------------------------------------------- proposed: physiology-anchored latent-class EM
def _kde_logpdf(train, x, bw=None):
    train = np.asarray(train, float)
    if bw is None:
        s = np.std(train); iq = np.subtract(*np.percentile(train, [75, 25])) / 1.34
        sig = min(s, iq) if iq > 0 else s
        bw = 0.9 * sig * len(train) ** (-0.2) + 1e-6
    d = (x[:, None] - train[None, :]) / bw
    return np.log(np.mean(np.exp(-0.5 * d ** 2), 1) / (bw * np.sqrt(2 * np.pi)) + 1e-300)


def _hist_logpdf(z_eval, z_fit, w, edges, alpha_counts):
    """weighted histogram density with Dirichlet pseudo-counts (prior from source)."""
    h = np.histogram(z_fit, edges, weights=w)[0] + alpha_counts
    dens = h / h.sum() / np.diff(edges)
    idx = np.clip(np.searchsorted(edges, z_eval) - 1, 0, len(h) - 1)
    return np.log(dens[idx] + 1e-300)


def est_pa_em(zs, ys, ms, zt, mt, tau, alpha=0.0, nbins=40, iters=300, dependence='ci', return_r=False, lk=None):
    """Physiology-anchored latent-class EM.
    Model: p_T(z, m) = sum_y pi_y q_y(z) k_y(m) [c_y(z,m)]
      k_y  : class-conditional density of the instrument m, transported from the source (KDE).
      q_y  : target class-conditional density of the DL score, unknown (histogram, EM-estimated).
      c_y  : within-class dependence between z and m (Gaussian copula with source correlation) if
             dependence='copula', else conditional independence.
    """
    edges = np.unique(np.quantile(np.concatenate([zs, zt]), np.linspace(0, 1, nbins + 1)))
    edges[0] -= 1e-6; edges[-1] += 1e-6
    if lk is None:
        lk = [_kde_logpdf(ms[ys == c], mt) for c in (0, 1)]
    # source class-conditional histograms as prior pseudo-counts
    prior = [np.histogram(zs[ys == c], edges)[0].astype(float) for c in (0, 1)]
    prior = [alpha * p / max(p.sum(), 1) * len(zt) for p in prior]
    if dependence == 'copula':
        # Gaussian copula: correlation of normal scores of (z, m) within class at the source
        rho, Gm = [], []
        for c in (0, 1):
            zz, mm = zs[ys == c], ms[ys == c]
            nz = norm.ppf(rankdata(zz) / (len(zz) + 1)); nm = norm.ppf(rankdata(mm) / (len(mm) + 1))
            rho.append(np.clip(np.corrcoef(nz, nm)[0, 1], -0.95, 0.95))
            Gm.append(norm.ppf(np.clip(np.searchsorted(np.sort(mm), mt) / (len(mm) + 1), 1e-3, 1 - 1e-3)))
    # init from source-calibrated posteriors
    r = np.clip(Platt().fit(zs, ys)(zt), 1e-4, 1 - 1e-4)
    pi = r.mean()
    for it in range(iters):
        lq = [_hist_logpdf(zt, zt, w, edges, prior[c]) for c, w in ((0, 1 - r), (1, r))]
        lc = [0.0, 0.0]
        if dependence == 'copula':
            for c, w in ((0, 1 - r), (1, r)):
                # target class-conditional CDF of z (weighted ECDF) -> normal scores
                o = np.argsort(zt); cw = np.cumsum(w[o]); cw = cw / cw[-1]
                Fz = np.empty_like(zt); Fz[o] = np.clip(cw - 0.5 * w[o] / max(w.sum(), 1e-9), 1e-3, 1 - 1e-3)
                a, b, p_ = norm.ppf(Fz), Gm[c], rho[c]
                lc[c] = -0.5 * np.log(1 - p_ ** 2) - (p_ ** 2 * (a ** 2 + b ** 2) - 2 * p_ * a * b) / (2 * (1 - p_ ** 2))
        l1 = np.log(pi) + lq[1] + lk[1] + lc[1]
        l0 = np.log(1 - pi) + lq[0] + lk[0] + lc[0]
        r_new = expit(l1 - l0)
        pi_new = np.clip(r_new.mean(), 1e-5, 1 - 1e-5)
        if np.max(np.abs(r_new - r)) < 1e-6:
            r = r_new; pi = pi_new; break
        r, pi = r_new, pi_new
    d = soft_metrics(zt, r, tau)
    if return_r:
        return d, r
    return d


def est_mixture_z(zs, ys, ms, zt, mt, tau, iters=300):
    """Ablation: same latent-class EM without the instrument (only z) -> two-Gaussian mixture
    on logits initialised from the source (Welinder et al. 2013-style)."""
    mu = [zs[ys == c].mean() for c in (0, 1)]; sd = [zs[ys == c].std() + 1e-3 for c in (0, 1)]; pi = ys.mean()
    for _ in range(iters):
        l1 = np.log(pi) + norm.logpdf(zt, mu[1], sd[1]); l0 = np.log(1 - pi) + norm.logpdf(zt, mu[0], sd[0])
        r = expit(l1 - l0); pi = np.clip(r.mean(), 1e-5, 1 - 1e-5)
        for c, w in ((0, 1 - r), (1, r)):
            mu[c] = np.sum(w * zt) / w.sum(); sd[c] = np.sqrt(np.sum(w * (zt - mu[c]) ** 2) / w.sum()) + 1e-3
    return soft_metrics(zt, r, tau)


def est_m_only_em(zs, ys, ms, zt, mt, tau):
    """Ablation: prevalence from the instrument alone (label-shift EM on m), sens/spec = source."""
    lk = [_kde_logpdf(ms[ys == c], mt) for c in (0, 1)]
    pi = ys.mean()
    for _ in range(500):
        r = expit(np.log(pi) + lk[1] - np.log(1 - pi) - lk[0]); pn = np.clip(r.mean(), 1e-5, 1 - 1e-5)
        if abs(pn - pi) < 1e-8:
            break
        pi = pn
    src = true_metrics(zs, ys, tau)
    d = _fill(pi, src['sens'], src['spec']); d['auroc'] = src['auroc']
    return d


# ---------------------------------------------------------------- joint latent states (composition-corrected anchors)
def joint_state_prior(Ms, Ss, Mt, iters=500, shrink=0.3):
    """Label-shift EM over joint label states using the multivariate instrument vector.
    Ms: (n,D) source instrument vectors, Ss: (n,) integer state ids, Mt: (m,D) target.
    k_s = Gaussian with covariance shrunk towards the pooled covariance. Returns (pi_t over states, log k_s(Mt))."""
    from scipy.stats import multivariate_normal
    states = np.unique(Ss); D = Ms.shape[1]
    pooled = np.cov(Ms.T) + 1e-6 * np.eye(D)
    L = np.zeros((len(Mt), len(states))); pi_s = np.zeros(len(states))
    for i, s in enumerate(states):
        X = Ms[Ss == s]; pi_s[i] = len(X) / len(Ms)
        C = np.cov(X.T) if len(X) > D + 2 else pooled
        C = (1 - shrink) * np.atleast_2d(C) + shrink * pooled
        L[:, i] = multivariate_normal(X.mean(0), C, allow_singular=True).logpdf(Mt)
    pi = pi_s.copy()
    for _ in range(iters):
        a = np.log(pi + 1e-300) + L; a -= a.max(1, keepdims=True); R = np.exp(a); R /= R.sum(1, keepdims=True)
        pn = R.mean(0)
        if np.abs(pn - pi).max() < 1e-8:
            break
        pi = pn
    return states, pi, L


def composition_corrected_lk(ms_c, ys_c, Ss_val, states, pi_t, mt_c):
    """Per-condition anchor densities k_{c,y}(m) rebuilt as target-weighted mixtures of per-state densities."""
    out = []
    for yv in (0, 1):
        comps, w = [], []
        for i, s in enumerate(states):
            sel = (Ss_val == s) & (ys_c == yv)
            if sel.sum() < 3:
                continue
            comps.append(_kde_logpdf(ms_c[sel], mt_c)); w.append(pi_t[i])
        if not comps:
            out.append(_kde_logpdf(ms_c[ys_c == yv], mt_c)); continue
        w = np.array(w) + 1e-12; w /= w.sum(); C = np.stack(comps, 1)
        out.append(np.log(np.exp(C - C.max(1, keepdims=True)) @ w + 1e-300) + C.max(1))
    return out


# ---------------------------------------------------------------- proposed v2: latent-physiology measurement model (LPM)
def _wiso(x, y, w, increasing=True):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(increasing=increasing).fit(x, y, sample_weight=w).predict(x)


def est_lpm(zt, mt, tau, grid, theta, side, sigma_m, eps=0.05, increasing=True, iters=200, morph=None,
            sigma_z0=None, return_r=False, err_samples=None, init=None, cell=False):
    """Latent-physiology measurement model.
    u ~ w (nonparametric on grid, target-specific)
    m | u ~ (1-eps) N(u, sigma_m^2) + eps * Uniform(grid range)      [instrument; metrology-calibrated]
    z | u ~ N(mu(u), sigma_z^2), mu monotone (isotonic, target-specific) [deployed DL readout]
    y = 1(u > theta) if side=='gt' else 1(u < theta)   [clinical definition at the TARGET site]
    (optional) morph: (n,) 0/1 deterministic morphology criterion multiplied into y.
    Conditional independence is assumed GIVEN u (not given y)."""
    G = len(grid); rng = grid[-1] - grid[0]
    mt = np.where(np.isnan(mt), np.nanmedian(mt), mt)
    if err_samples is None:
        lm = np.log((1 - eps) * norm.pdf(mt[:, None], grid[None, :], sigma_m) + eps / rng + 1e-300)  # (n,G)
    else:  # empirical (metrology) error density m - u, KDE of expert-vs-instrument differences
        e = np.asarray(err_samples, float); e = e[np.isfinite(e)]
        bw = 1.06 * min(np.std(e), np.subtract(*np.percentile(e, [75, 25])) / 1.34) * len(e) ** -0.2
        diff = (mt[:, None] - grid[None, :])
        dg = np.linspace(-rng, rng, 2001); kd = np.exp(_kde_logpdf(e, dg, bw))
        dens = np.interp(diff, dg, kd, left=0, right=0)
        lm = np.log(dens + 1e-3 / rng)
    # init: w from deconvolution-free histogram of m; mu from regression of z on m
    w = np.histogram(np.clip(mt, grid[0], grid[-1]), np.r_[grid - (grid[1] - grid[0]) / 2, grid[-1] + (grid[1] - grid[0]) / 2])[0] + 1.0
    w = w / w.sum()
    o = np.argsort(mt); mu_m = _wiso(mt[o], zt[o], np.ones(len(zt)), increasing)
    mu = np.interp(grid, mt[o], mu_m)
    sz = sigma_z0 if sigma_z0 else np.std(zt - np.interp(mt, mt[o], mu_m)) + 1e-3
    if init is not None:
        w, mu, sz = [np.copy(v) if hasattr(v, 'copy') else v for v in init]
    for it in range(iters):
        lz = norm.logpdf(zt[:, None], mu[None, :], sz)
        a = np.log(w + 1e-300)[None, :] + lm + lz
        a -= a.max(1, keepdims=True); Pst = np.exp(a); Pst /= Pst.sum(1, keepdims=True)
        w_new = Pst.mean(0)
        # M-step for mu: weighted isotonic regression of z on grid
        W = Pst.sum(0) + 1e-9
        zbar = (Pst * zt[:, None]).sum(0) / W
        mu_new = _wiso(grid, zbar, W, increasing)
        sz = np.sqrt(np.sum(Pst * (zt[:, None] - mu_new[None, :]) ** 2) / len(zt)) + 1e-3
        conv = np.abs(w_new - w).max() < 1e-6
        w, mu = w_new, mu_new
        if conv:
            break
    if cell:  # sensitivity variant (v2.2): each grid node represents [g-h/2, g+h/2); count the fraction of the cell beyond theta
        h = grid[1] - grid[0]
        wcell = np.clip((grid + h / 2 - theta) / h, 0, 1) if side == 'gt' else np.clip((theta - (grid - h / 2)) / h, 0, 1)
        r = Pst @ wcell
    else:
        ind = (grid > theta) if side == 'gt' else (grid < theta)
        r = Pst[:, ind].sum(1)
    if morph is not None:
        r = r * morph
    d = soft_metrics(zt, np.clip(r, 0, 1), tau)
    if return_r:
        return d, r, (w, mu, sz)
    return d


def est_lpm_ci(zt, mt, tau, grid, theta, side, sigma_m, bias=0.0, morph=None, increasing=True, B=100,
               sig_mult=(0.7, 1.0, 1.4), bias_shift=(-5.0, 0.0, 5.0), eps=0.05, seed=0, level=0.95, B_alt=15):
    """Point estimate + percentile bootstrap CI (target resampling, warm-started EM) + knowledge-uncertainty
    interval (union of bootstrap CIs over plausible instrument models: sigma x {0.7,1,1.4}, bias +-5)."""
    rng = np.random.RandomState(seed); n = len(zt); a = (1 - level) / 2
    K = ['prev', 'sens', 'spec', 'ppv']
    out = {}
    union_lo = {k: np.inf for k in K}; union_hi = {k: -np.inf for k in K}
    settings = [(sm, 0.0) for sm in sig_mult] + [(1.0, bs) for bs in bias_shift if bs != 0.0]
    for sm, bs in settings:
            th = theta + bs
            d, r, st = est_lpm(zt, mt, tau, grid, th, side, sigma_m * sm, eps=eps, increasing=increasing, morph=morph, return_r=True)
            boots = {k: [] for k in K}
            Bk = B if (sm == 1.0 and bs == 0.0) else B_alt
            for b in range(Bk):
                idx = rng.randint(n, size=n)
                db = est_lpm(zt[idx], mt[idx], tau, grid, th, side, sigma_m * sm, eps=eps, increasing=increasing,
                             morph=None if morph is None else morph[idx], init=st, iters=25)
                for k in K: boots[k].append(db[k])
            for k in K:
                lo, hi = np.nanpercentile(boots[k], [100 * a, 100 * (1 - a)])
                union_lo[k] = min(union_lo[k], lo); union_hi[k] = max(union_hi[k], hi)
                if sm == 1.0 and bs == 0.0:
                    out[k] = d[k]; out[k + '_lo'] = lo; out[k + '_hi'] = hi
    for k in K:
        out[k + '_rlo'] = union_lo[k]; out[k + '_rhi'] = union_hi[k]
    return out
