"""Builds every table and figure of the BSPC manuscript from stored results (no new experiments).
Inputs: results/v07_dev_cpsc, results/v13_confirm_v2.2, results/v13_pntd_v2.2, results/site_level_analysis.csv,
results/v11_patient_bootstrap/summary.csv, results/v06_rater_band, results/v01_feature_validation, data_proc/*_feats.csv,
results/v02_models/scores_*.npz.  Outputs: manuscript_bspc/tables/*.csv, tables.json, figures/*.png
"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'src'))
from paths import ROOT, DATA  # noqa: E402
import os, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

P = f'{ROOT}'; OUT = _os.environ.get('ECG_PAPER_OUT', _os.path.dirname(_os.path.abspath(__file__))); T = {}
rng = np.random.RandomState(0)
COND = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']
CN = {'AF': 'AF', '1dAVb': '1st-degree AVB', 'RBBB': 'RBBB', 'LBBB': 'LBBB', 'SB': 'Sinus bradycardia', 'ST': 'Sinus tachycardia'}
SITE = {'code15': 'CODE-15%', 'codetest': 'CODE-test', 'cpsc': 'CPSC-2018', 'isp': 'ISP', 'pntd': 'PNTD'}
STAGES = [('Development', 'v07_dev_cpsc', 'CPSC-trained models -> ISP, CODE-test, CODE-15%'),
          ('Confirmatory', 'v13_confirm_v2.2', 'CODE-15%-trained models -> CPSC, ISP, CODE-test'),
          ('Held-out site', 'v13_pntd_v2.2', 'all 9 models -> PNTD (after amendments v2.1, v2.2)')]
MAIN = ['Rule reference', 'Latent-physiology model', 'CBPE', 'CM-ATC', 'CM-DoC', 'EM prior adaptation', 'BBSE', 'No adaptation']
RAW = {'CBPE': 'CBPE', 'CM-ATC': 'CM-ATC', 'CM-DoC': 'CM-DoC', 'EM prior adaptation': 'LS-EM', 'BBSE': 'BBSE', 'No adaptation': 'Source'}
FAMC = {'Rule reference': '#1baf7a', 'Latent-physiology model': '#7fcdb0', 'CBPE': '#2a78d6', 'CM-ATC': '#6ea4e6',
        'CM-DoC': '#a9c8f0', 'EM prior adaptation': '#eb6834', 'BBSE': '#f2a07e', 'No adaptation': '#8a8984'}
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'savefig.dpi': 300})


def load_stage(run):
    d = pd.read_csv(f'{P}/results/{run}/estimates_long.csv')
    def comp(name, scalar, af):
        x = d[((d.method == scalar) & (d.cond != 'AF')) | ((d.method == af) & (d.cond == 'AF'))].copy(); x['method'] = name; return x
    parts = [comp('Rule reference', 'Rule-ref(calib)', 'Rule-ref'), comp('Latent-physiology model', 'LPM', 'PA-EM(ci)')]
    for k, v in RAW.items():
        x = d[d.method == v].copy(); x['method'] = k; parts.append(x)
    D = pd.concat(parts); D['abs_err'] = (D.est - D.true).abs()
    return D


# ---------------- Table 1: datasets
rows = []
for s in ['code15', 'codetest', 'cpsc', 'isp', 'pntd']:
    fs = sorted(glob.glob(f'{P}/data_proc/{s}_feats.csv') + glob.glob(f'{P}/data_proc/{s}_p*_feats.csv'))
    f = pd.concat([pd.read_csv(x) for x in fs])
    r = {'Dataset': SITE[s], 'Records': len(f), 'Patients': f.patient_id.nunique() if s not in ('cpsc', 'isp') else 'n/a (record-level)'}
    for c in COND:
        r[CN[c]] = 'not annotated' if f[c].isna().all() else f'{int(f[c].sum())} ({100 * f[c].mean():.1f}%)'
    rows.append(r)
T['table1_datasets'] = pd.DataFrame(rows)

# ---------------- Table 2: deployed models, AUROC
rows = []
for fn in sorted(glob.glob(f'{P}/results/v02_models/scores_*.npz')):
    tag = os.path.basename(fn)[7:-4]; src, seed = tag.rsplit('_s', 1); R = np.load(fn, allow_pickle=True)
    def mauc(Y, Z):
        a = []
        for j in range(6):
            y = Y[:, j]; m = ~np.isnan(y) & ~np.isnan(R['val_Y'][:, j]).all() if False else ~np.isnan(y)
            if np.isnan(R['val_Y'][:, j]).all() or m.sum() == 0: continue
            if y[m].sum() >= 15 and y[m].sum() < m.sum(): a.append(roc_auc_score(y[m], Z[m, j]))
        return np.mean(a) if a else np.nan
    r = {'source': src, 'seed': int(seed), 'source validation': mauc(R['val_Y'], R['val_logits'])}
    for t in ['code15', 'codetest', 'cpsc', 'isp', 'pntd']:
        if f'{t}_logits' in R.files: r[t] = mauc(R[f'{t}_Y'], R[f'{t}_logits'])
    rows.append(r)
A = pd.DataFrame(rows).groupby('source').agg(['mean', 'std'])
tab = []
for src in A.index:
    r = {'Source (training) dataset': SITE[src]}
    for col in ['source validation', 'code15', 'codetest', 'cpsc', 'isp', 'pntd']:
        if (col, 'mean') in A.columns and not np.isnan(A.loc[src, (col, 'mean')]) and col != src:
            r['Source validation' if col == 'source validation' else SITE[col]] = f"{A.loc[src, (col, 'mean')]:.3f} ± {A.loc[src, (col, 'std')]:.3f}"
    tab.append(r)
T['table2_model_auroc'] = pd.DataFrame(tab).fillna('—')

# ---------------- Table 3: main results per stage (cluster bootstrap over (source site, condition))
rows = []; stage_data = {}
for st, run, desc in STAGES:
    D = load_stage(run); stage_data[st] = D
    for met in ['ppv', 'spec', 'sens', 'prev']:
        x = D[D.metric == met].pivot_table(index=['source', 'seed', 'target', 'cond'], columns='method', values='abs_err')
        cols = [m for m in MAIN if m in x.columns]; x = x[cols].dropna()
        cl = np.array([f'{i[0]}|{i[3]}' for i in x.index]); G = [np.where(cl == u)[0] for u in np.unique(cl)]
        B = np.array([x.iloc[np.concatenate([G[i] for i in rng.randint(len(G), size=len(G))])].mean().values for _ in range(2000)])
        for j, m in enumerate(cols):
            rows.append(dict(stage=st, metric=met, method=m, n_problems=len(x), n_clusters=len(G), MAE=x[m].mean(),
                             lo=np.percentile(B[:, j], 2.5), hi=np.percentile(B[:, j], 97.5)))
R3 = pd.DataFrame(rows); T['table3_main_long'] = R3
MET = {'ppv': 'PPV', 'spec': 'Specificity', 'sens': 'Sensitivity', 'prev': 'Prevalence'}
wide = []
for st, _, desc in STAGES:
    for met in ['ppv', 'spec', 'sens', 'prev']:
        g = R3[(R3.stage == st) & (R3.metric == met)].set_index('method')
        r = {'Stage': st, 'Metric': MET[met], 'Problems': int(g.n_problems.iloc[0])}
        for m in MAIN:
            r[m] = f"{g.loc[m, 'MAE']:.3f} [{g.loc[m, 'lo']:.3f}, {g.loc[m, 'hi']:.3f}]" if m in g.index else '—'
        wide.append(r)
T['table3_main'] = pd.DataFrame(wide)

# ---------------- Table 4: institution-level contrasts
S = pd.read_csv(f'{P}/results/site_level_analysis.csv')
S = S[S.contrast.isin(['Rule - CBPE', 'PA - CBPE', 'Rule - CM-ATC', 'PA - CM-ATC', 'PA - Rule'])].copy()
S['contrast'] = S.contrast.str.replace('PA', 'Latent model').str.replace('Rule', 'Rule reference')
T['table4_institution'] = pd.DataFrame({'Metric': S.metric.map(MET), 'Contrast (error difference)': S.contrast,
    'Mean difference [crossed bootstrap 95% CI]': [f'{a:+.3f} [{b:+.3f}, {c:+.3f}]' for a, b, c in zip(S.mean_diff, S.crossed_lo, S.crossed_hi)],
    'Pairs favouring first': S.pairs_negative,
    'Leave-one-institution-out range': [f'{min(r):+.3f} to {max(r):+.3f}' for r in S[['LOO_drop_CODE', 'LOO_drop_CPSC', 'LOO_drop_ISP', 'LOO_drop_PNTD']].values]})

# ---------------- Table 5: patient-level bootstrap (PNTD)
PB = pd.read_csv(f'{P}/results/v11_patient_bootstrap/summary.csv')
PB['method'] = PB.method.replace({'PA': 'Latent-physiology model', 'Rule composite': 'Rule reference'})
T['table5_patient_bootstrap'] = pd.DataFrame({'Metric': PB.metric.map(MET), 'Estimator': PB.method,
    'MAE [95% CI]': [f'{a:.3f} [{b:.3f}, {c:.3f}]' for a, b, c in zip(PB['mean'], PB['lo'], PB['hi'])],
    'Latent model minus estimator [95% CI]': ['—' if pd.isna(a) else f'{a:+.3f} [{b:+.3f}, {c:+.3f}]' for a, b, c in zip(PB.diff_PA_minus, PB.diff_lo, PB.diff_hi)]})

# ---------------- Supplementary S1: per-condition PNTD
D = stage_data['Held-out site']
x = D[D.metric.isin(['ppv', 'spec', 'sens', 'prev']) & D.method.isin(['Rule reference', 'Latent-physiology model', 'CBPE', 'CM-ATC'])]
g = x.groupby(['cond', 'metric', 'method']).abs_err.mean().unstack('method')[['Rule reference', 'Latent-physiology model', 'CBPE', 'CM-ATC']].reset_index()
g['cond'] = g.cond.map(CN); g['metric'] = g.metric.map(MET)
T['tableS1_pntd_per_condition'] = g.round(3).rename(columns={'cond': 'Condition', 'metric': 'Metric'})
# S2: true metric ranges per stage (context)
rows = []
for st, _, _ in STAGES:
    D = stage_data[st]; y = D[(D.method == 'CBPE')]
    for met in ['ppv', 'spec', 'sens', 'prev']:
        v = y[y.metric == met].true
        rows.append(dict(Stage=st, Metric=MET[met], **{'Median true value': round(v.median(), 3), 'Range': f'{v.min():.3f}–{v.max():.3f}'}))
T['tableS2_true_metric_ranges'] = pd.DataFrame(rows)
# S3: CBPE failure frequency and disagreement alarm
rows = []
for st, _, _ in STAGES:
    D = stage_data[st]
    p = D[D.metric == 'ppv'].pivot_table(index=['source', 'seed', 'target', 'cond'], columns='method', values='est')
    t = D[D.metric == 'ppv'].groupby(['source', 'seed', 'target', 'cond']).true.first()
    p = p[['CBPE', 'Rule reference']].dropna(); t = t.loc[p.index]
    bad = (p.CBPE - t).abs() > 0.15; dis = (p.CBPE - p['Rule reference']).abs()
    auc = roc_auc_score(bad, dis) if bad.nunique() > 1 else np.nan
    rows.append(dict(Stage=st, Problems=len(p), **{'CBPE PPV error > 0.15': f'{bad.mean() * 100:.0f}%',
                     'Alarm AUROC (|CBPE − rule| flags CBPE error > 0.15)': round(auc, 3)}))
T['tableS3_cbpe_failure_alarm'] = pd.DataFrame(rows)
# S4: rater band
rb = pd.read_csv(f'{P}/results/v06_rater_band/rater_band.csv')
g = rb.groupby(['source', 'seed', 'target', 'cond'])[['ppv', 'sens', 'spec']].agg(lambda s: s.max() - s.min()).reset_index()
T['tableS4_rater_band'] = g.groupby('target')[['ppv', 'sens', 'spec']].median().round(3).reset_index().rename(columns={
    'target': 'Target', 'ppv': 'Median range of true PPV across raters', 'sens': 'Sensitivity', 'spec': 'Specificity'})
T['tableS4_rater_band']['Target'] = T['tableS4_rater_band'].Target.map(SITE)
T['tableS4_rater_band']['Problems'] = g.groupby('target').size().values
# S5: metrology
V = pd.read_csv(f'{P}/results/v01_feature_validation/isp_features_vs_expert.csv'); rows = []
for half, sel in [('development (odd IDs)', V.ID % 2 == 1), ('test (even IDs)', V.ID % 2 == 0)]:
    for a, b, nm in [('pr_ms', 'exp_pr', 'PR interval'), ('qrs_ms', 'exp_qrs', 'QRS duration')]:
        e = (V[sel][a] - V[sel][b]).dropna()
        rows.append({'Measurement': nm, 'Half': half, 'n': len(e), 'Bias (ms)': round(e.mean(), 1),
                     'Robust SD (ms)': round(1.4826 * np.median(np.abs(e - e.median())), 1), 'MAE (ms)': round(e.abs().mean(), 1),
                     'Pearson r': round(V[sel][[a, b]].corr().iloc[0, 1], 3)})
T['tableS5_metrology'] = pd.DataFrame(rows)

os.makedirs(f'{OUT}/tables', exist_ok=True); os.makedirs(f'{OUT}/figures', exist_ok=True)
for k, v in T.items(): v.to_csv(f'{OUT}/tables/{k}.csv', index=False)
json.dump({k: v.astype(str).to_dict(orient='split') for k, v in T.items()}, open(f'{OUT}/tables/tables.json', 'w'), indent=0)

# ================= FIGURES =================
F = f'{OUT}/figures'
# Fig 1: study design
fig, ax = plt.subplots(figsize=(7.4, 4.0)); ax.axis('off'); ax.set_xlim(-1, 101); ax.set_ylim(-1, 56)
def box(x, y, w, h, txt, fc='#f4f4f2', ec='#52514e', fs=7.0, ha='center'):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.8))
    if ha == 'center':
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, linespacing=1.35)
    else:
        ax.text(x + 1.5, y + h / 2, txt, ha='left', va='center', fontsize=fs, linespacing=1.35)
def arr(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='#52514e', lw=0.8))
box(0, 38, 22, 15, 'Source datasets\nCODE-15% (Brazil)\nCPSC-2018 (China)\nISP')
box(26, 38, 22, 15, '1D ResNet, 3 seeds\nper source\n= 9 deployed models\n(threshold: max-F1)')
box(52, 38, 22, 15, 'Unlabelled target:\nmodel scores +\nclassical measurements\n(HR, PR, QRS, RR)')
box(78, 38, 22, 15, 'Label-free estimates:\nPPV, specificity,\nsensitivity,\nprevalence')
arr(22, 45.5, 26, 45.5); arr(48, 45.5, 52, 45.5); arr(74, 45.5, 78, 45.5)
box(0, 9, 32, 24, 'Estimator families\n- confidence-based:\n   CBPE, CM-ATC, CM-DoC\n- label-shift: EM, BBSE\n- physiological reference:\n   guideline rule,\n   latent-physiology model', fc='#ffffff', ha='left')
box(34, 9, 32, 24, 'Stages (protocols frozen first)\n1 Development:\n   CPSC models -> 3 targets\n2 Confirmatory:\n   CODE-15% models -> 3 targets\n3 Held-out site:\n   9 models -> PNTD (v2.1, v2.2)', fc='#ffffff', ha='left')
box(68, 9, 32, 24, 'Scoring (labels never used\nby the estimators)\n- site labels: gold standard,\n   expert majority, reports\n- bootstrap: cluster, patient,\n   institution level', fc='#ffffff', ha='left')
arr(89, 38, 89, 33)
ax.text(0, 3, 'Institutions: CODE (CODE-15% + CODE-test, Brazil), CPSC (China), ISP, PNTD (Brazil, 8 states, multi-device).', fontsize=6.6, color='#52514e')
ax.text(0, 0, 'Conditions: AF, 1st-degree AV block, RBBB, LBBB, sinus bradycardia, sinus tachycardia.', fontsize=6.6, color='#52514e')
fig.savefig(f'{F}/fig1_study_design.png', bbox_inches='tight'); plt.close(fig)

# Fig 2: label-definition shift
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
for s, c in [('codetest', '#2a78d6'), ('pntd', '#6ea4e6'), ('isp', '#eb6834')]:
    f = pd.read_csv(f'{P}/data_proc/{s}_feats.csv'); v = f.loc[f.SB == 1, 'hr'].dropna()
    axs[0].hist(v, bins=np.arange(30, 70, 1.5), histtype='step', lw=1.4, color=c, density=True, label=f'{SITE[s]} (n={len(v)})')
yl = axs[0].get_ylim()[1]
for xv, lab, dx, ha in [(50, 'SBC 2022:\n<50 bpm', 0.6, 'left'), (60, 'AHA/ESC:\n<60 bpm', 0.6, 'left')]:
    axs[0].axvline(xv, color='#8a8984', ls='--', lw=0.8); axs[0].text(xv + dx, yl * 0.97, lab, fontsize=6.5, color='#52514e', ha=ha, va='top')
axs[0].set_xlabel('Measured heart rate of SB-labelled records (bpm)'); axs[0].set_ylabel('Density'); axs[0].legend(frameon=False, fontsize=6.5, loc='center left', bbox_to_anchor=(0.0, 0.62))
axs[0].set_title('a  Sinus bradycardia definition', loc='left', fontsize=9)
for s, c in [('cpsc', '#eb6834'), ('isp', '#2a78d6'), ('codetest', '#6ea4e6'), ('pntd', '#1baf7a')]:
    f = pd.read_csv(f'{P}/data_proc/{s}_feats.csv'); v = f.loc[f.RBBB == 1, 'qrs_ms'].dropna()
    axs[1].hist(v, bins=np.arange(60, 200, 5), histtype='step', lw=1.4, color=c, density=True, label=f'{SITE[s]} (n={len(v)})')
axs[1].axvline(110, color='#8a8984', ls='--', lw=0.8); axs[1].text(108, axs[1].get_ylim()[1] * 0.72, '120 ms threshold\n(instrument\nbias −10 ms)', fontsize=6.5, color='#52514e', ha='right', va='top')
axs[1].set_xlabel('Measured QRS duration of RBBB-labelled records (ms)'); axs[1].legend(frameon=False, fontsize=6.5, loc='upper right')
axs[1].set_title('b  RBBB definition (CPSC includes incomplete RBBB)', loc='left', fontsize=9)
fig.tight_layout(); fig.savefig(f'{F}/fig2_label_definition_shift.png', bbox_inches='tight'); plt.close(fig)

# Fig 3: MAE by stage, 4 main estimators
M4 = ['Rule reference', 'Latent-physiology model', 'CBPE', 'CM-ATC']
fig, axs = plt.subplots(1, 4, figsize=(7.4, 3.0), sharey=True)
for ax, met in zip(axs, ['ppv', 'spec', 'sens', 'prev']):
    for i, (st, _, _) in enumerate(STAGES):
        for k, m in enumerate(M4):
            g = R3[(R3.stage == st) & (R3.metric == met) & (R3.method == m)].iloc[0]
            yy = i + (k - 1.5) * 0.17
            ax.errorbar(g.MAE, yy, xerr=[[g.MAE - g.lo], [g.hi - g.MAE]], fmt='o', ms=4, color=FAMC[m], ecolor=FAMC[m], lw=1, capsize=0,
                        label=m if (i == 0 and met == 'ppv') else None)
    ax.set_title(MET[met] + ' MAE', fontsize=9); ax.grid(axis='x', color='#e6e5e0', lw=0.6); ax.set_axisbelow(True); ax.set_xlim(left=0)
axs[0].set_yticks(range(3)); axs[0].set_yticklabels([s[0] for s in STAGES]); axs[0].invert_yaxis()
fig.legend(loc='lower center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f'{F}/fig3_mae_by_stage.png', bbox_inches='tight'); plt.close(fig)

# Fig 4: estimated vs true PPV on PNTD
D = stage_data['Held-out site']; fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, m in zip(axs, ['CBPE', 'Rule reference', 'Latent-physiology model']):
    s = D[(D.metric == 'ppv') & (D.method == m)]
    for src, mk in [('code15', 'o'), ('cpsc', 's'), ('isp', '^')]:
        q = s[s.source == src]; ax.scatter(q.true, q.est, s=16, marker=mk, color=FAMC[m], alpha=0.85, edgecolors='white', lw=0.4, label=f'{SITE[src]} models')
    ax.plot([0, 1], [0, 1], color='#8a8984', lw=0.8, ls='--'); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_title(f'{m}\nMAE {s.abs_err.mean():.3f}', fontsize=8.5); ax.set_xlabel('True PPV (site labels)'); ax.grid(color='#e6e5e0', lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel('Label-free estimate')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f'{F}/fig4_pntd_ppv_scatter.png', bbox_inches='tight'); plt.close(fig)

# Fig 5: institution-level pairs
G = pd.read_csv(f'{P}/results/site_level_pairs.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, met in zip(axs, ['ppv', 'spec']):
    x = G[G.metric == met].copy(); x['lab'] = [f'{SITE[a]} → {SITE[b]}' for a, b in zip(x.source, x.target)]
    x = x.sort_values('CBPE'); y = np.arange(len(x))
    for col, m in [('CBPE', 'CBPE'), ('CM-ATC', 'CM-ATC'), ('PA', 'Latent-physiology model'), ('Rule', 'Rule reference')]:
        ax.scatter(x[col], y, s=18, color=FAMC[m], label=m, zorder=3)
    for yi, a, b in zip(y, x.Rule, x.CBPE): ax.plot([a, b], [yi, yi], color='#d0cfca', lw=0.8, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(x.lab, fontsize=6.5); ax.set_title(f'{MET[met]}: mean absolute error per source→target pair', fontsize=8.5)
    ax.grid(axis='x', color='#e6e5e0', lw=0.6); ax.set_axisbelow(True); ax.set_xlim(left=0)
axs[1].legend(frameon=False, fontsize=6.5, loc='lower right')
fig.tight_layout(); fig.savefig(f'{F}/fig5_institution_pairs.png', bbox_inches='tight'); plt.close(fig)

# Graphical abstract
fig, ax = plt.subplots(figsize=(7.0, 2.9)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
box(0, 9, 24, 22, 'ECG model trained\nat hospital A,\ndeployed at hospital B\nwithout labels', fs=7.5)
box(30, 22, 36, 14, 'Confidence-based estimate\ncarries A\'s label semantics\nPPV error 0.25-0.48 (stage means)', fc='#e6effb', fs=7)
box(30, 4, 36, 14, 'Guideline rule on classical\nmeasurements at B\nPPV error 0.06-0.13 (stage means)', fc='#e4f5ee', fs=7)
box(73, 6, 27, 28, '4 institutions, 9 models,\n6 conditions\n\nreference better for PPV\nand specificity (9/9 pairs);\nconfidence-based better\nfor sensitivity', fs=7)
arr(24, 23, 30, 29); arr(24, 17, 30, 11); arr(66, 29, 73, 24); arr(66, 11, 73, 16)
fig.savefig(f'{F}/graphical_abstract.png', bbox_inches='tight'); plt.close(fig)
print('done'); print(T['table3_main'].to_string())
