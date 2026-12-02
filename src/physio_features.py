"""Classical, physically-defined ECG measurements (the 'measurement instrument').

All features are in physical units (ms, bpm, mV) and are computed WITHOUT any learning,
so that their class-conditional distributions can plausibly transfer across sites.
Input: 12-lead ECG in mV, lead order I,II,III,aVR,aVL,aVF,V1..V6, sampled at FS=400 Hz.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

FS = 400
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
_SOS_BP = butter(2, [0.5, 40], btype='band', fs=FS, output='sos')
_SOS_QRS = butter(2, [5, 30], btype='band', fs=FS, output='sos')

FEATURE_NAMES = ['hr', 'rr_cv', 'rr_madsd', 'rr_irr', 'n_beats', 'qrs_ms', 'pr_ms', 'p_amp', 'p_snr',
                 'v1_term', 'v1_area', 'v6_term', 'i_term', 'i_area', 'v6_area', 'tmpl_corr', 'noise_mv']


def _nan_feats():
    return {k: np.nan for k in FEATURE_NAMES}


def detect_r(x):
    """x: (T,12) band-passed. Returns R-peak sample indices (multi-lead energy detector)."""
    y = sosfiltfilt(_SOS_QRS, x, axis=0)
    e = np.sum(np.abs(np.diff(y, axis=0)), axis=1)
    w = int(0.08 * FS)
    e = np.convolve(e, np.ones(w) / w, mode='same')
    if e.max() <= 0:
        return np.array([], int)
    thr = 0.3 * np.percentile(e, 99)
    pk, _ = find_peaks(e, height=thr, distance=int(0.27 * FS))
    # refine to max |signal| in the energy-weighted lead within +-50 ms
    lead = np.argmax(np.sum(np.abs(y), axis=0))
    out = []
    for p in pk:
        a, b = max(0, p - int(0.05 * FS)), min(len(x), p + int(0.05 * FS))
        out.append(a + np.argmax(np.abs(x[a:b, lead])))
    return np.unique(np.array(out, int))


def extract(sig, valid=None, qrs_frac=0.05, p_frac=0.2):
    """sig: (T,12) mV at FS. valid: (start,end) of non-padded region. Returns dict of features."""
    f = _nan_feats()
    if valid is not None:
        sig = sig[valid[0]:valid[1]]
    if sig.shape[0] < 4 * FS or not np.isfinite(sig).all():
        return f
    x = sosfiltfilt(_SOS_BP, sig, axis=0)
    r = detect_r(x)
    pre, post = int(0.36 * FS), int(0.44 * FS)
    r = r[(r > pre) & (r < len(x) - post)]
    if len(r) < 4:
        f['n_beats'] = len(r)
        return f
    rr = np.diff(r) / FS * 1000.0  # ms
    f['n_beats'] = len(r)
    f['hr'] = 60000.0 / np.median(rr)
    f['rr_cv'] = np.std(rr) / np.mean(rr)
    d = np.abs(np.diff(rr))
    f['rr_madsd'] = np.median(d) / np.median(rr)
    f['rr_irr'] = np.mean(d > 0.08 * np.median(rr))  # fraction of successive RR changes > 8%
    # median beat template
    beats = np.stack([x[i - pre:i + post] for i in r])  # (B, L, 12)
    tm = np.median(beats, axis=0)  # (L,12)
    tm = tm - np.median(tm[int(0.02 * FS):int(0.06 * FS)], axis=0)  # crude baseline (early PR/TP)
    flat = beats.reshape(len(r), -1)
    t0 = tm.reshape(-1)
    cc = [np.corrcoef(b, t0)[0, 1] for b in flat]
    f['tmpl_corr'] = float(np.nanmedian(cc))
    f['noise_mv'] = float(np.median(np.std(beats - tm[None], axis=0)))
    # spatial velocity for QRS boundaries
    v = np.sum(np.abs(np.gradient(tm, axis=0)), axis=1) * FS / 1000.0  # mV/ms summed over leads
    c = pre  # R position in template
    vmax = v[c - int(0.06 * FS):c + int(0.06 * FS)].max()
    base = np.median(v[int(0.0 * FS):int(0.08 * FS)])
    thr = base + qrs_frac * (vmax - base)
    on = c
    lim_on = c - int(0.12 * FS)
    while on > lim_on and v[on] > thr:
        on -= 1
    # allow brief dips: continue if v rises again within 10 ms
    off = c
    lim_off = c + int(0.20 * FS)
    while off < lim_off:
        if v[off] > thr:
            off += 1
            continue
        nxt = v[off:off + int(0.012 * FS)]
        if len(nxt) and nxt.max() > thr:
            off += int(np.argmax(nxt > thr)) + 1
            continue
        break
    f['qrs_ms'] = (off - on) / FS * 1000.0
    # P wave: lead II template (index 1) in window [on-300ms, on-40ms]
    a, b = max(0, on - int(0.30 * FS)), on - int(0.04 * FS)
    if b - a > int(0.08 * FS):
        seg = tm[a:b, 1].copy()
        # remove linear trend between window ends
        seg = seg - np.linspace(seg[0], seg[-1], len(seg))
        k = np.argmax(np.abs(seg))
        pamp = seg[k]
        f['p_amp'] = float(pamp)
        # P SNR: template P amplitude vs beat-to-beat noise in that window
        nz = np.median(np.std(beats[:, a:b, 1] - tm[None, a:b, 1], axis=0)) + 1e-4
        f['p_snr'] = float(abs(pamp) / nz)
        # P onset: walk left from peak until |seg| < 20% of |peak|
        j = k
        while j > 0 and abs(seg[j]) > p_frac * abs(pamp):
            j -= 1
        f['pr_ms'] = (on - (a + j)) / FS * 1000.0
    # morphology: terminal 40 ms of QRS and total QRS area (mV*ms)
    term = slice(max(on, off - int(0.04 * FS)), off)
    qrs = slice(on, off)
    dt = 1000.0 / FS
    for name, li in [('v1', 6), ('v6', 11), ('i', 0)]:
        f[f'{name}_term'] = float(np.mean(tm[term, li])) if off > on else np.nan
    f['v1_area'] = float(np.sum(tm[qrs, 6]) * dt)
    f['i_area'] = float(np.sum(tm[qrs, 0]) * dt)
    f['v6_area'] = float(np.sum(tm[qrs, 11]) * dt)
    return f
