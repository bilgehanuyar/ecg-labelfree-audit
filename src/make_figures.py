"""Figures from an estimates_long.csv. python make_figures.py <eval_dir> [label]"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ev = sys.argv[1]; lab = sys.argv[2] if len(sys.argv) > 2 else ''
d = pd.read_csv(f'{ev}/estimates_long.csv')
# primary composite: LPM for scalar-defined conditions, PA-EM(ci) for AF
pa = d[((d.method == 'LPM') & (d.cond != 'AF')) | ((d.method == 'PA-EM(ci)') & (d.cond == 'AF'))].copy(); pa['method'] = 'PA (proposed)'
d = pd.concat([d, pa])
FAM = {'Source': 'none', 'CBPE': 'conf', 'CM-ATC': 'conf', 'CM-DoC': 'conf', 'LS-EM': 'ls', 'BBSE': 'ls',
       'Rule-ref': 'phys', 'Rule-ref(calib)': 'phys', 'PA-EM-joint(ci)': 'phys', 'PA (proposed)': 'phys'}
COL = {'none': '#8a8984', 'conf': '#2a78d6', 'ls': '#eb6834', 'phys': '#1baf7a'}
NAMES = {'conf': 'confidence-based', 'ls': 'label-shift', 'phys': 'physiology-anchored', 'none': 'no adaptation'}
M = list(FAM)
key = ['source', 'seed', 'target', 'cond']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#52514e'})
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
rng = np.random.RandomState(0)
for ax, met in zip(axes, ['ppv', 'spec', 'sens', 'prev']):
    x = d[(d.metric == met) & d.method.isin(M)].pivot_table(index=key, columns='method', values='abs_err')[M].dropna()
    cl = [str(i[2:]) for i in x.index]; uc = sorted(set(cl)); groups = [np.where(np.array(cl) == u)[0] for u in uc]
    B = np.array([x.iloc[np.concatenate([groups[i] for i in rng.randint(len(groups), size=len(groups))])].mean().values for _ in range(1000)])
    mu = x.mean().values; lo, hi = np.percentile(B, [2.5, 97.5], 0)
    y = np.arange(len(M))
    ax.barh(y, mu, color=[COL[FAM[m]] for m in M], height=0.6)
    ax.errorbar(mu, y, xerr=[mu - lo, hi - mu], fmt='none', ecolor='#0b0b0b', lw=0.8, capsize=2)
    for yi, v, h in zip(y, mu, hi): ax.text(h + hi.max() * 0.03, yi, f'{v:.3f}', va='center', fontsize=7, color='#52514e')
    ax.set_xlim(0, hi.max() * 1.3)
    ax.set_title(f'{met.upper() if met != "spec" else "Specificity"} MAE (n={len(x)})'); ax.set_yticks(y); ax.set_yticklabels(M)
    ax.invert_yaxis(); ax.grid(axis='x', color='#e6e5e0', lw=0.6); ax.set_axisbelow(True)
from matplotlib.patches import Patch
fig.legend([Patch(color=COL[k]) for k in ['none', 'conf', 'ls', 'phys']], [NAMES[k] for k in ['none', 'conf', 'ls', 'phys']],
           loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle(f'Label-free estimation error of deployed-model performance {lab}', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f'{ev}/fig_mae.png', dpi=200, bbox_inches='tight')

# scatter: estimated vs true PPV and sensitivity, CBPE vs PA
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
for ax, met in zip(axes, ['ppv', 'sens']):
    for m, c, mk in [('CBPE', COL['conf'], 'o'), ('PA (proposed)', COL['phys'], 's')]:
        s = d[(d.metric == met) & (d.method == m)]
        ax.scatter(s.true, s.est, s=14, color=c, marker=mk, alpha=0.8, label=m, edgecolors='white', linewidths=0.5)
    ax.plot([0, 1], [0, 1], color='#8a8984', lw=0.8, ls='--'); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel(f'true {met.upper()} (site labels)'); ax.set_ylabel(f'label-free estimate'); ax.set_title(met.upper())
    ax.grid(color='#e6e5e0', lw=0.6); ax.set_axisbelow(True)
axes[0].legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(f'{ev}/fig_scatter.png', dpi=200, bbox_inches='tight')
print('saved figures to', ev)
