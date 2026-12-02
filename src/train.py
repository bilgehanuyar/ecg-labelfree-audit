"""Train the deployed DL model on one source site, then score all sites.

python train.py --source cpsc --seed 0 --epochs 40
Outputs results/<run>/scores_<source>_s<seed>.npz with logits for source-val and every target site.
Patient-level split of the source (80/20, fixed by seed-independent hash) -> train / val.
"""
from paths import ROOT, DATA
import argparse, os, sys, time, json, hashlib
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from models import ResNet1d

P = f'{ROOT}/data_proc'
COND = ['AF', '1dAVb', 'RBBB', 'LBBB', 'SB', 'ST']


def load(site):
    if site == 'code15':
        parts = sorted(f for f in os.listdir(P) if f.startswith('code15_p') and f.endswith('.npz'))
        ds = [np.load(f'{P}/{f}') for f in parts]
        return {k: np.concatenate([d[k] for d in ds]) for k in ['X100', 'Y', 'rec_id', 'patient_id']}
    d = np.load(f'{P}/{site}.npz')
    return {k: d[k] for k in ['X100', 'Y', 'rec_id', 'patient_id']}


_GROUPS = None


def patient_split(pids, frac_val=0.2, site=None):
    """Hash split on split_group (= patient id united with exact-duplicate links, see dedup.py)."""
    global _GROUPS
    if site is not None:
        if _GROUPS is None:
            import pandas as pd
            g = pd.read_csv(f'{P}/split_groups.csv', dtype=str)
            _GROUPS = {(a, b): c for a, b, c in zip(g.site, g.patient_id, g.split_group)}
        pids = [_GROUPS.get((site, p), p) for p in pids]
    h = np.array([int(hashlib.md5(p.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for p in pids])
    return h >= frac_val, h < frac_val  # train, val


def predict(model, X, bs=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs].astype(np.float32)).transpose(1, 2)
            out.append(model(xb).numpy())
    return np.concatenate(out)


def mean_auc(y, z):
    a = []
    for j in range(y.shape[1]):
        m = ~np.isnan(y[:, j])
        if m.sum() > 0 and 0 < y[m, j].sum() < m.sum():
            a.append(roc_auc_score(y[m, j], z[m, j]))
    return float(np.mean(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--bs', type=int, default=128); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--max_train', type=int, default=0)
    ap.add_argument('--targets', default='cpsc,isp,codetest,code15')
    ap.add_argument('--run', default='v02_models')
    a = ap.parse_args()
    out = f'{ROOT}/results/{a.run}'; os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(2)
    S = load(a.source)
    tr, va = patient_split(S['patient_id'], site=a.source)
    itr = np.where(tr)[0]
    if a.max_train and len(itr) > a.max_train:
        itr = np.random.RandomState(123).choice(itr, a.max_train, replace=False)
    Xtr, Ytr = S['X100'][itr], S['Y'][itr]
    Xva, Yva = S['X100'][va], S['Y'][va]
    label_mask = ~np.all(np.isnan(S['Y']), 0)  # conditions annotated at the source
    model = ResNet1d(n_out=6)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    # positive class weighting (sqrt of imbalance) to help rare labels converge
    prev = np.nanmean(Ytr, 0); pw = torch.tensor(np.sqrt((1 - prev) / np.clip(prev, 1e-3, None)), dtype=torch.float32)
    pw = torch.nan_to_num(pw, nan=1.0)
    best, best_state, bad, log = -1, None, 0, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(Xtr)); tl = 0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            xb = torch.from_numpy(Xtr[b].astype(np.float32)).transpose(1, 2)
            xb = xb * torch.empty(len(b), 1, 1).uniform_(0.8, 1.2)
            yb = torch.from_numpy(Ytr[b]); m = ~torch.isnan(yb)
            z = model(xb)
            l = F.binary_cross_entropy_with_logits(z[m], torch.nan_to_num(yb)[m], pos_weight=pw.expand_as(z)[m])
            opt.zero_grad(); l.backward(); opt.step(); tl += l.item() * len(b)
        sched.step()
        zva = predict(model, Xva); auc = mean_auc(Yva, zva)
        log.append(dict(ep=ep, loss=tl / len(perm), val_auc=auc, sec=time.time() - t0)); print(log[-1], flush=True)
        if auc > best:
            best, bad = auc, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    tag = f'{a.source}_s{a.seed}'
    torch.save(best_state, f'{out}/model_{tag}.pt')
    res = {'val_logits': predict(model, Xva), 'val_Y': Yva, 'val_rec': S['rec_id'][va], 'label_mask': label_mask}
    for t in a.targets.split(','):
        if t == a.source:
            continue
        try:
            T = load(t)
        except Exception as e:
            print('skip', t, e); continue
        res[f'{t}_logits'] = predict(model, T['X100']); res[f'{t}_Y'] = T['Y']; res[f'{t}_rec'] = T['rec_id']
        print(t, 'mean AUROC', mean_auc(T['Y'][:, label_mask], res[f'{t}_logits'][:, label_mask]), flush=True)
    np.savez_compressed(f'{out}/scores_{tag}.npz', **res)
    json.dump(dict(args=vars(a), log=log, best_val_auc=best, n_train=len(itr), n_val=int(va.sum())), open(f'{out}/train_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
