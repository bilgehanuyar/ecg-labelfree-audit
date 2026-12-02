"""Re-score saved models on (re)processed target sites: python rescore.py <run> <tag> <targets,...>"""
from paths import ROOT, DATA
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from models import ResNet1d
from train import load, predict
run, tag, targets = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
d = f'{ROOT}/results/{run}'
torch.set_num_threads(1)
m = ResNet1d(n_out=6); m.load_state_dict(torch.load(f'{d}/model_{tag}.pt')); m.eval()
R = dict(np.load(f'{d}/scores_{tag}.npz', allow_pickle=True))
for t in targets:
    T = load(t)
    R[f'{t}_logits'] = predict(m, T['X100']); R[f'{t}_Y'] = T['Y']; R[f'{t}_rec'] = T['rec_id']
    print(tag, 'rescored', t, len(T['Y']))
np.savez_compressed(f'{d}/scores_{tag}.npz', **R)
