"""Milestone 3 - ResNet-50 baseline experiments (exploratory classification of dataset-labelled Normal and
Osteoporosis knee radiographs). Research pilot; not a diagnostic system.

Usage (run from the project root or anywhere; paths are resolved relative to this file's project):
    python training_script.py verify                 # environment, data, test-lock and determinism checks
    python training_script.py fixed E1 [E2 E3 E4 E1u]  # fixed train/validation runs (validation-selected checkpoints)
    python training_script.py cv E1 [--repeats 0]      # group-aware CV on the 234 development images
    python training_script.py test                     # one-time locked test evaluation (after the selection record exists)

Positive class: Osteoporosis (index 1). Normal = index 0. Threshold 0.5 on P(Osteoporosis) throughout (never tuned).
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2.functional as TF
from PIL import Image
from sklearn import metrics as skm
from torchvision.models import ResNet50_Weights, resnet50

# ----------------------------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / 'Preprocessing_Results'
OUT = ROOT / 'ResNet50_Results'
CKPT, RUNS, FIG = OUT / 'checkpoints', OUT / 'runs', OUT / 'figures'
MASKED_DIR = OUT / 'derived_inputs' / 'knee_crop_marker_masked'
for d in (OUT, CKPT, RUNS, FIG):
    d.mkdir(parents=True, exist_ok=True)

CLASSES = ['Normal', 'Osteoporosis']
SEED = 42
N_THREADS = 10

# ----------------------------------------------------------------------------------------------- configuration
BASE = {
    'architecture': {'name': 'resnet50', 'weights': 'torchvision IMAGENET1K_V2', 'head': 'Dropout(p=0.5) -> Linear(2048, 2)',
                     'output': '2 logits; softmax only when probabilities are computed', 'input': '3x224x224 (grayscale replicated)',
                     'batchnorm': 'all BatchNorm layers kept in eval mode (ImageNet running statistics frozen; small batches)'},
    'transfer_learning': {'stage1': {'trainable': ['fc'], 'epochs': 5, 'lr': 1e-3},
                          'stage2': {'trainable': ['layer4', 'fc'], 'max_epochs': 45, 'lr': 1e-4,
                                     'schedule': 'cosine annealing from lr to 0 over 45 epochs (fixed, validation-independent)'}},
    'optimizer': {'name': 'AdamW', 'weight_decay': 1e-4, 'betas': [0.9, 0.999]},
    'batch_size': 16, 'max_epochs': 50,
    'early_stopping': {'monitor': 'validation cross-entropy (unweighted)', 'patience': 10, 'min_stage2_epochs': 5,
                       'checkpoint': 'epoch with the lowest validation loss'},
    'loss': 'CrossEntropyLoss', 'class_weighting': 'balanced (n / (2 * n_class)) from the training partition',
    'threshold': 0.5, 'positive_class': 'Osteoporosis', 'seed': SEED,
    'augmentation_base': {'rotation_deg': 5.0, 'translate_frac': 0.04, 'scale': [0.95, 1.05], 'brightness_factor': [0.9, 1.1],
                          'contrast_factor': [0.9, 1.1], 'gaussian_noise': {'p': 0.3, 'sigma': [0.0, 0.02]},
                          'flips': 'none (laterality and anatomical orientation preserved)'},
    'augmentation_resolution': {'p': 0.8, 'scale_factor': [0.4, 1.0], 'down': 'antialiased bilinear',
                                'up': 'bilinear or bicubic (random)', 'mild_blur': {'p': 0.25, 'sigma': [0.3, 1.0]}},
}
EXPERIMENTS = {
    'E1': {'name': 'Standard ResNet-50', 'masked': False, 'res_aug': False, 'class_weighted': True},
    'E2': {'name': 'Resolution-aware ResNet-50', 'masked': False, 'res_aug': True, 'class_weighted': True},
    'E3': {'name': 'Marker-controlled ResNet-50', 'masked': True, 'res_aug': False, 'class_weighted': True},
    'E4': {'name': 'Combined controlled ResNet-50', 'masked': True, 'res_aug': True, 'class_weighted': True},
    'E1u': {'name': 'E1 without class weighting (class-weight investigation)', 'masked': False, 'res_aug': False,
            'class_weighted': False},
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------------------------- reproducibility
def set_determinism(seed=SEED):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(N_THREADS)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def verify_test_lock():
    """Recompute the SHA-256 of every locked test image; raise if anything differs."""
    lock = json.loads((PRE / 'test_set_lock.json').read_text())
    sp = pd.read_csv(PRE / 'train_validation_test_split.csv')
    test = sp[sp.assigned_split == 'test'].sort_values('image_id')
    if sorted(test.image_id) != sorted(lock['image_ids']):
        raise RuntimeError('test-set membership differs from test_set_lock.json')
    now = {r.image_id: sha256(PRE / r.path_knee_crop) for _, r in test.iterrows()}
    bad = [k for k, v in now.items() if v != lock['file_sha256'][k]]
    comb = hashlib.sha256(json.dumps(now, sort_keys=True).encode()).hexdigest()
    if bad or comb != lock['combined_sha256']:
        raise RuntimeError(f'TEST LOCK VERIFICATION FAILED: {bad}')
    return {'n_test': len(now), 'combined_sha256': comb, 'status': 'verified'}


# ----------------------------------------------------------------------------------------------- data
def load_split():
    sp = pd.read_csv(PRE / 'train_validation_test_split.csv')
    sp['y'] = (sp['class'] == 'Osteoporosis').astype(int)
    return sp


def load_images(sp, masked):
    """uint8 tensor [N,1,224,224] from the locked knee_crop PNGs (or their marker-masked derived copies)."""
    arr = []
    for _, r in sp.iterrows():
        p = (MASKED_DIR / r['class'] / f'{r.image_id}.png') if masked else (PRE / r.path_knee_crop)
        a = np.array(Image.open(p))
        assert a.shape == (224, 224) and a.dtype == np.uint8, p
        arr.append(a)
    return torch.from_numpy(np.stack(arr))[:, None]


def to_input(x_uint8_or_float):
    x = x_uint8_or_float.float() / 255.0 if x_uint8_or_float.dtype == torch.uint8 else x_uint8_or_float
    x = x.repeat(1, 3, 1, 1)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)


def _u(g, a, b):
    return float(a + (b - a) * torch.rand(1, generator=g))


def degrade_resolution(x, factor, up_mode='bilinear'):
    """Down-sample a float image batch [B,1,H,W] by `factor` (antialiased) and resize back; proportions unchanged."""
    s = max(8, int(round(224 * factor)))
    d = TF.resize(x, [s, s], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    m = TF.InterpolationMode.BICUBIC if up_mode == 'bicubic' else TF.InterpolationMode.BILINEAR
    return TF.resize(d, [224, 224], interpolation=m, antialias=False).clamp(0, 1)


def augment(xb, g, res_aug, cfg=BASE):
    """Training-only augmentation, per sample, parameters drawn from a seeded generator."""
    A, R = cfg['augmentation_base'], cfg['augmentation_resolution']
    out = []
    for x in xb.float() / 255.0:
        x = x[None]
        x = TF.affine(x, angle=_u(g, -A['rotation_deg'], A['rotation_deg']),
                      translate=[round(_u(g, -A['translate_frac'], A['translate_frac']) * 224),
                                 round(_u(g, -A['translate_frac'], A['translate_frac']) * 224)],
                      scale=_u(g, *A['scale']), shear=[0.0, 0.0], interpolation=TF.InterpolationMode.BILINEAR, fill=0.0)
        if res_aug and torch.rand(1, generator=g) < R['p']:
            x = degrade_resolution(x, _u(g, *R['scale_factor']), 'bicubic' if torch.rand(1, generator=g) < 0.5 else 'bilinear')
            if torch.rand(1, generator=g) < R['mild_blur']['p']:
                x = TF.gaussian_blur(x, kernel_size=[5, 5], sigma=[_u(g, *R['mild_blur']['sigma'])] * 2)
        x = x * _u(g, *A['brightness_factor'])
        m = x.mean()
        x = (x - m) * _u(g, *A['contrast_factor']) + m
        if torch.rand(1, generator=g) < A['gaussian_noise']['p']:
            x = x + torch.randn(x.shape, generator=g) * _u(g, *A['gaussian_noise']['sigma'])
        out.append(x.clamp(0, 1)[0])
    return torch.stack(out)


# ----------------------------------------------------------------------------------------------- model
def build_model():
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(2048, 2))
    torch.manual_seed(SEED)                       # deterministic head initialisation
    nn.init.kaiming_uniform_(m.fc[1].weight, a=5 ** 0.5); nn.init.zeros_(m.fc[1].bias)
    return m.to(memory_format=torch.channels_last)


def set_stage(m, stage):
    for p in m.parameters():
        p.requires_grad = False
    train_mods = [m.fc] if stage == 1 else [m.layer4, m.fc]
    for mod in train_mods:
        for p in mod.parameters():
            p.requires_grad = True
    return [p for p in m.parameters() if p.requires_grad]


def model_train_mode(m):
    m.eval()                 # BatchNorm stays in eval mode (frozen statistics)
    m.fc.train()             # dropout active in the head


def lr_at(epoch, cfg=BASE):
    """Learning rate for global epoch index (0-based). Stage 1 constant; stage 2 cosine to 0 over its max epochs."""
    s1, s2 = cfg['transfer_learning']['stage1'], cfg['transfer_learning']['stage2']
    if epoch < s1['epochs']:
        return s1['lr']
    t = epoch - s1['epochs']
    return 0.5 * s2['lr'] * (1 + np.cos(np.pi * t / s2['max_epochs']))


@torch.no_grad()
def predict(m, X, bs=32):
    m.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(m(to_input(X[i:i + bs])), 1)[:, 1])
    return torch.cat(out).numpy()


def class_weights(y):
    n = len(y); c = np.bincount(y, minlength=2)
    return torch.tensor(n / (2 * c), dtype=torch.float32)


def train_model(Xtr, ytr, exp, Xva=None, yva=None, fixed_epochs=None, log_prefix=''):
    """Two-stage transfer learning. With validation data: early stopping + best-validation checkpoint.
    With fixed_epochs (CV): trains exactly that many global epochs on the same schedule and returns the final model."""
    E = EXPERIMENTS[exp]
    set_determinism(SEED)
    m = build_model()
    w = class_weights(ytr.numpy()) if E['class_weighted'] else None
    crit = nn.CrossEntropyLoss(weight=w)
    g = torch.Generator().manual_seed(SEED)
    s1 = BASE['transfer_learning']['stage1']['epochs']
    max_ep = fixed_epochs if fixed_epochs is not None else BASE['max_epochs']
    hist, best, best_state, bad = [], (np.inf, -1), None, 0
    opt = None
    for ep in range(max_ep):
        if ep == 0 or ep == s1:
            params = set_stage(m, 1 if ep < s1 else 2)
            opt = torch.optim.AdamW(params, lr=lr_at(ep), weight_decay=BASE['optimizer']['weight_decay'])
        for pg in opt.param_groups:
            pg['lr'] = lr_at(ep)
        model_train_mode(m)
        perm = torch.randperm(len(Xtr), generator=g)
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for i in range(0, len(perm), BASE['batch_size']):
            idx = perm[i:i + BASE['batch_size']]
            xb = to_input(augment(Xtr[idx], g, E['res_aug']))
            yb = ytr[idx]
            opt.zero_grad(set_to_none=True)
            logits = m(xb)
            loss = crit(logits, yb)
            loss.backward(); opt.step()
            tl += loss.item() * len(idx); tc += int((logits.argmax(1) == yb).sum()); tn += len(idx)
        row = {'epoch': ep + 1, 'stage': 1 if ep < s1 else 2, 'lr': lr_at(ep), 'train_loss': tl / tn, 'train_acc': tc / tn,
               'epoch_seconds': None}
        if Xva is not None:
            p = predict(m, Xva)
            yv = yva.numpy()
            row.update(val_loss=float(skm.log_loss(yv, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
                       val_acc=float(((p >= 0.5) == yv).mean()),
                       val_balanced_acc=float(skm.balanced_accuracy_score(yv, (p >= 0.5).astype(int))),
                       val_auc=float(skm.roc_auc_score(yv, p)))
        row['epoch_seconds'] = round(time.time() - t0, 1)
        hist.append(row)
        print(log_prefix, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        if Xva is not None:
            if row['val_loss'] < best[0] - 1e-4:
                best, bad = (row['val_loss'], ep + 1), 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
            if ep + 1 > s1 + BASE['early_stopping']['min_stage2_epochs'] and bad >= BASE['early_stopping']['patience']:
                print(log_prefix, f'early stop at epoch {ep + 1}; best epoch {best[1]}', flush=True)
                break
    if best_state is not None:
        m.load_state_dict(best_state)
    return m, pd.DataFrame(hist), best[1]


# ----------------------------------------------------------------------------------------------- metrics
def metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int); p = np.asarray(p); yh = (p >= thr).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, yh, labels=[0, 1]).ravel()
    sd = lambda a, b: float(a / b) if b else float('nan')
    sens, spec = sd(tp, tp + fn), sd(tn, tn + fp)
    ppv, npv = sd(tp, tp + fp), sd(tn, tn + fn)
    f1o = sd(2 * ppv * sens, ppv + sens) if not np.isnan(ppv) else float('nan')
    f1n = sd(2 * npv * spec, npv + spec) if not np.isnan(npv) else float('nan')
    return {'n': len(y), 'accuracy': sd(tp + tn, len(y)), 'balanced_accuracy': (sens + spec) / 2,
            'precision_osteoporosis': ppv, 'recall_sensitivity_osteoporosis': sens, 'specificity': spec,
            'f1_osteoporosis': f1o, 'precision_normal': npv, 'recall_normal': spec, 'f1_normal': f1n,
            'macro_f1': np.nanmean([f1o, f1n]),
            'roc_auc': float(skm.roc_auc_score(y, p)) if len(set(y)) == 2 else float('nan'),
            'pr_auc_osteoporosis': float(skm.average_precision_score(y, p)) if len(set(y)) == 2 else float('nan'),
            'log_loss': float(skm.log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def bootstrap_ci(y, p, n_boot=2000, seed=SEED, groups=None):
    """Stratified (by class) percentile bootstrap. Resampling unit = split_group_id (one image per group in the pilot,
    so group and image resampling coincide here)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    idx0, idx1 = np.nonzero(y == 0)[0], np.nonzero(y == 1)[0]
    rows = []
    for _ in range(n_boot):
        s = np.concatenate([rng.choice(idx0, len(idx0)), rng.choice(idx1, len(idx1))])
        rows.append(metrics(y[s], p[s]))
    B = pd.DataFrame(rows)
    return {k: (float(B[k].quantile(0.025)), float(B[k].quantile(0.975))) for k in B.columns
            if k not in ('n', 'tn', 'fp', 'fn', 'tp')}


# ----------------------------------------------------------------------------------------------- shortcut probes
def shortcut_probes(m, sp_sub, X_orig, X_masked):
    """Counterfactual inputs on held-out images: marker masked (only images with a reviewed marker) and
    resolution reduced to each RES_LEVELS fraction (bilinear). Returns per-image P(Osteoporosis) under each condition."""
    out = pd.DataFrame({'image_id': sp_sub.image_id.values, 'label': sp_sub['class'].values, 'y': sp_sub.y.values,
                        'p_osteo': predict(m, X_orig), 'p_osteo_marker_masked': predict(m, X_masked)})
    xf = X_orig.float() / 255.0
    for f in RES_LEVELS:          # 100 % = p_osteo (unchanged input)
        out[f'p_osteo_res{f}'] = predict(m, degrade_resolution(xf, f))
    return out


RES_LEVELS = [0.8, 0.6, 0.4, 0.2]   # predefined resolution levels (fraction of 224 px), bilinear down + bilinear up


# ----------------------------------------------------------------------------------------------- commands
def environment():
    env = {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
           'torch': torch.__version__, 'torchvision': torchvision.__version__, 'numpy': np.__version__,
           'pandas': pd.__version__, 'cuda_available': torch.cuda.is_available(), 'device': 'cpu',
           'torch_threads': N_THREADS, 'mkldnn_enabled': torch.backends.mkldnn.is_available(),
           'deterministic_algorithms': True, 'memory_format': 'channels_last'}
    try:
        import sklearn
        env['scikit_learn'] = sklearn.__version__
        ps = 'Get-CimInstance Win32_Processor | % Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)'
        r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=60)
        cpu, ram = [s.strip() for s in r.stdout.strip().splitlines()][:2]
        env.update(cpu_name=cpu, ram_gb=float(ram), logical_cpus=os.cpu_count())
        env['pip_freeze'] = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True,
                                           timeout=120).stdout.splitlines()
    except Exception as e:                       # noqa: BLE001 - record, do not fail
        env['hardware_query_error'] = str(e)
    return env


def cmd_verify():
    set_determinism()
    out = {'test_lock': verify_test_lock()}
    sp = load_split()
    out['split_counts'] = sp.groupby(['assigned_split', 'class']).size().unstack().to_dict()
    assert sp.split_group_id.groupby(sp.split_group_id).size().max() == 1 or \
        sp.groupby('split_group_id').assigned_split.nunique().max() == 1, 'group crosses splits'
    out['groups_cross_splits'] = int((sp.groupby('split_group_id').assigned_split.nunique() > 1).sum())
    cv = pd.read_csv(PRE / 'cv_folds_development_pool.csv')
    out['cv_uses_test_images'] = int(cv.record_id.isin(sp[sp.assigned_split == 'test'].image_id).sum())
    out['cv_group_leaks'] = int(cv.groupby(['repeat', 'split_group_id']).fold.nunique().gt(1).sum())
    out['masked_inputs_present'] = int(sum((MASKED_DIR / r['class'] / f'{r.image_id}.png').exists() for _, r in sp.iterrows()))
    # masked test inputs are derived from locked files: record their hashes too
    t = sp[sp.assigned_split == 'test']
    mh = {r.image_id: sha256(MASKED_DIR / r['class'] / f'{r.image_id}.png') for _, r in t.iterrows()}
    (OUT / 'masked_test_set_lock.json').write_text(json.dumps(
        {'derived_from': 'test_set_lock.json knee_crop files', 'file_sha256': mh,
         'combined_sha256': hashlib.sha256(json.dumps(mh, sort_keys=True).encode()).hexdigest()}, indent=1))
    # determinism: two identical short training passes must give identical losses
    X = load_images(sp[sp.assigned_split == 'train'].head(32), False)
    y = torch.tensor(sp[sp.assigned_split == 'train'].head(32).y.values)
    losses = []
    for _ in range(2):
        set_determinism(); m = build_model(); params = set_stage(m, 2)
        opt = torch.optim.AdamW(params, lr=1e-4); g = torch.Generator().manual_seed(SEED); model_train_mode(m)
        ls = []
        for i in range(0, 32, 16):
            opt.zero_grad(); l = nn.functional.cross_entropy(m(to_input(augment(X[i:i + 16], g, True))), y[i:i + 16])
            l.backward(); opt.step(); ls.append(l.item())
        losses.append(ls)
    out['determinism_check'] = {'run1': losses[0], 'run2': losses[1], 'identical': losses[0] == losses[1]}
    out['environment'] = environment()
    (OUT / 'environment_and_verification.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != 'environment'}, indent=1, default=str))


def cmd_fixed(exps):
    verify_test_lock()
    sp = load_split()
    tr, va = sp[sp.assigned_split == 'train'], sp[sp.assigned_split == 'validation']
    for exp in exps:
        E = EXPERIMENTS[exp]
        t0 = time.time()
        Xtr, Xva = load_images(tr, E['masked']), load_images(va, E['masked'])
        ytr, yva = torch.tensor(tr.y.values), torch.tensor(va.y.values)
        try:
            m, hist, best_ep = train_model(Xtr, ytr, exp, Xva, yva, log_prefix=f'[{exp}]')
        except Exception as e:                   # noqa: BLE001 - failures are recorded, not hidden
            (RUNS / f'{exp}_FAILED.txt').write_text(repr(e)); print(f'[{exp}] FAILED', e); continue
        hist.insert(0, 'experiment', exp)
        hist.to_csv(RUNS / f'{exp}_history.csv', index=False)
        pv = predict(m, Xva)
        vm = metrics(va.y.values, pv)
        pd.DataFrame({'image_id': va.image_id.values, 'label': va['class'].values, 'y': va.y.values, 'p_osteo': pv}).to_csv(
            RUNS / f'{exp}_validation_predictions.csv', index=False)
        probes = shortcut_probes(m, va, load_images(va, False), load_images(va, True))
        probes.to_csv(RUNS / f'{exp}_validation_shortcut_probes.csv', index=False)
        meta = {'experiment': exp, **E, 'config': BASE, 'random_seed': SEED, 'best_epoch': int(best_ep),
                'epochs_run': int(len(hist)), 'selection': 'lowest validation loss (no test data used)',
                'validation_metrics': vm, 'train_counts': tr['class'].value_counts().to_dict(),
                'class_weights': class_weights(ytr.numpy()).tolist() if E['class_weighted'] else None,
                'optimizer': {'name': 'AdamW', 'weight_decay': BASE['optimizer']['weight_decay'],
                              'lr_stage1': 1e-3, 'lr_stage2': 1e-4, 'schedule': BASE['transfer_learning']['stage2']['schedule']},
                'training_seconds': round(time.time() - t0, 1), 'torch': torch.__version__, 'torchvision': torchvision.__version__}
        torch.save({'model_state_dict': m.state_dict(), 'metadata': meta}, CKPT / f'{exp}_best.pth')
        (RUNS / f'{exp}_metadata.json').write_text(json.dumps(meta, indent=1, default=float))
        print(f'[{exp}] done; best epoch {best_ep}; validation', {k: round(v, 3) for k, v in vm.items() if isinstance(v, float)}, flush=True)


def cmd_cv(exps, repeats):
    verify_test_lock()
    sp = load_split().set_index('image_id')
    cv = pd.read_csv(PRE / 'cv_folds_development_pool.csv')
    assert not cv.record_id.isin(sp[sp.assigned_split == 'test'].index).any(), 'test image in CV pool'
    for exp in exps:
        E = EXPERIMENTS[exp]
        meta = json.loads((RUNS / f'{exp}_metadata.json').read_text())
        n_ep = meta['best_epoch']           # epochs chosen on the fixed validation split, never on a CV test fold
        for rep in repeats:
            c = cv[cv.repeat == rep]
            for fold in sorted(c.fold.unique()):
                tag = f'{exp}_r{rep}_f{fold}'
                if (RUNS / 'cv' / f'{tag}_predictions.csv').exists():
                    print('skip existing', tag); continue
                tr_ids, te_ids = c[c.fold != fold].record_id, c[c.fold == fold].record_id
                tr, te = sp.loc[tr_ids].reset_index(), sp.loc[te_ids].reset_index()
                assert not set(tr.split_group_id) & set(te.split_group_id), 'group leak in CV'
                t0 = time.time()
                m, hist, _ = train_model(load_images(tr, E['masked']), torch.tensor(tr.y.values), exp,
                                         fixed_epochs=n_ep, log_prefix=f'[{tag}]')
                (RUNS / 'cv').mkdir(exist_ok=True)
                hist.insert(0, 'run', tag); hist.to_csv(RUNS / 'cv' / f'{tag}_history.csv', index=False)
                pr = shortcut_probes(m, te, load_images(te, E['masked']), load_images(te, True))
                pr.insert(0, 'fold', fold); pr.insert(0, 'repeat', rep); pr.insert(0, 'experiment', exp)
                pr.to_csv(RUNS / 'cv' / f'{tag}_predictions.csv', index=False)
                print(f'[{tag}] epochs {n_ep}, {time.time() - t0:.0f}s,', {k: round(v, 3) for k, v in
                      metrics(pr.y, pr.p_osteo).items() if k in ('roc_auc', 'balanced_accuracy')}, flush=True)


def cmd_test():
    """One-time evaluation of the pre-selected configuration on the locked test set."""
    log = OUT / 'test_evaluation_log.json'
    if log.exists():
        raise SystemExit(f'Test set already evaluated ({log}); refusing a second evaluation.')
    rec = json.loads((OUT / 'model_selection_record.json').read_text())   # written BEFORE the test set is opened
    exp = rec['selected_experiment']
    print('selection record:', exp, rec['written_at'])
    lock = verify_test_lock()
    sp = load_split()
    te = sp[sp.assigned_split == 'test']
    ck = torch.load(CKPT / f'{exp}_best.pth', weights_only=False)
    m = build_model(); m.load_state_dict(ck['model_state_dict'])
    E = EXPERIMENTS[exp]
    X = load_images(te, E['masked'])
    pr = shortcut_probes(m, te, X, load_images(te, True))
    p = pr.p_osteo.values
    mt = metrics(te.y.values, p); ci = bootstrap_ci(te.y.values, p)
    row = {'experiment': exp, 'checkpoint': f'checkpoints/{exp}_best.pth', 'best_epoch': ck['metadata']['best_epoch'], **mt,
           **{f'{k}_ci_low': v[0] for k, v in ci.items()}, **{f'{k}_ci_high': v[1] for k, v in ci.items()}}
    pd.DataFrame([row]).to_csv(OUT / 'final_test_results.csv', index=False)
    pr.insert(0, 'experiment', exp); pr.to_csv(RUNS / 'test_predictions.csv', index=False)
    log.write_text(json.dumps({'lock': lock, 'experiment': exp, 'evaluated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                               'evaluations_of_test_set': 1, 'selection_record_written_at': rec['written_at']}, indent=1))
    print({k: round(v, 3) for k, v in row.items() if isinstance(v, float)})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'fixed', 'cv', 'test'])
    ap.add_argument('exps', nargs='*', default=['E1', 'E2', 'E3', 'E4'])
    ap.add_argument('--repeats', nargs='*', type=int, default=[0])
    a = ap.parse_args()
    if a.cmd == 'verify':
        cmd_verify()
    elif a.cmd == 'fixed':
        cmd_fixed(a.exps)
    elif a.cmd == 'cv':
        cmd_cv(a.exps, a.repeats)
    else:
        cmd_test()
