"""Pilot-set selection from the existing manifests, file hashing, and the PyTorch dataset used for later training."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

import config as C


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def select_pilot():
    """Pilot = single-knee subset, Normal and Osteoporosis, one representative per split_group_id.
    Returns (pilot dataframe, list of problems). Nothing is substituted if an image is missing."""
    sk = pd.read_csv(C.SINGLE_KNEE_SUBSET)
    pm = pd.read_csv(C.PRESENTATION_MANIFEST)
    cm = pd.read_csv(C.CLEANED_MANIFEST)
    problems = []
    p = sk[sk.is_group_representative.astype(bool) & sk.label.isin(C.PILOT_CLASSES)].copy()
    # cross-check with the bias-analysis flag that defined the pilot
    flag = set(pm.loc[pm.single_knee_presentation_overlap.astype(bool) & pm.is_group_representative.astype(bool), 'record_id'])
    if set(p.record_id) != flag:
        problems.append(f'pilot selection differs from single_knee_presentation_overlap ({len(set(p.record_id) ^ flag)} records)')
    if not p.split_group_id.is_unique:
        problems.append('more than one representative per split_group_id')
    cols = ['record_id', 'source_path', 'source_path_relative', 'sha256', 'content_id', 'exact_group_id', 'near_dup_cluster_id',
            'split_group_size', 'size_bytes', 'label_source', 'perceptual_review_flag']
    p = p.merge(cm[cols], on='record_id', how='left', validate='one_to_one')
    pcols = ['record_id', 'upsample_residual', 'upsampled_2x_suspected', 'manual_review_flag', 'manual_review_reason', 'view_confidence']
    p = p.merge(pm[pcols].rename(columns={'manual_review_flag': 'bias_review_flag', 'manual_review_reason': 'bias_review_reason',
                                          'view_confidence': 'view_confidence_bias'}), on='record_id', how='left', validate='one_to_one')
    for c in C.PILOT_CLASSES:
        n = int((p.label == c).sum())
        if n != C.EXPECTED_COUNTS[c]:
            problems.append(f'{c}: expected {C.EXPECTED_COUNTS[c]}, found {n}')
    p['cleaned_abspath'] = p.cleaned_path.map(lambda s: str(C.PROJECT_ROOT / Path(s.replace('\\', '/'))))
    p['folder_class'] = p.cleaned_path.map(lambda s: Path(s.replace('\\', '/')).parent.name)
    bad = p[p.folder_class != p.label]
    for _, r in bad.iterrows():
        problems.append(f'{r.record_id}: label {r.label} but stored in folder {r.folder_class}')
    return p.sort_values(['label', 'record_id']).reset_index(drop=True), problems


def conflict_keys():
    """sha256 / content ids / near-duplicate clusters involved in any label conflict (from the cleaning stage)."""
    cc = pd.read_csv(C.CROSS_CLASS_CONFLICTS)
    ex = pd.read_csv(C.EXCLUDED_IMAGES)
    exc = ex[ex.reason_code.astype(str).str.contains('CONFLICT')]
    return {'sha256': set(cc.sha256) | set(exc.sha256), 'content_id': set(cc.content_id) | set(exc.content_id),
            'near_dup_cluster_id': set(exc.near_dup_cluster_id.dropna()) - {''}}


# ---------------------------------------------------------------- PyTorch dataset (no training happens here)
def make_torch_dataset(split_csv, split, variant='knee_crop', three_channel=True):
    """Return a torch Dataset over the processed PNGs of one split. Tensor transform: [0,1] scaling, channel
    replication to 3 (ImageNet weights expect RGB), ImageNet mean/std. Identical for every split; augmentation is
    deliberately not defined here and must be added to the training split only when training starts."""
    import torch
    from torch.utils.data import Dataset
    from torchvision.transforms import v2 as T
    from PIL import Image

    df = pd.read_csv(split_csv)
    df = df[df.assigned_split == split].reset_index(drop=True)
    classes = C.PILOT_CLASSES
    tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                    T.Lambda(lambda x: x.expand(3, -1, -1) if three_channel and x.shape[0] == 1 else x),
                    T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD) if three_channel else T.Identity()])

    class KneeXrayPilot(Dataset):
        def __len__(self): return len(df)

        def __getitem__(self, i):
            r = df.iloc[i]
            path = C.RESULTS_DIR / r[f'path_{variant}']
            with Image.open(path) as im:
                x = tf(im.convert('L'))
            return x, classes.index(r['class']), r['image_id']

    return KneeXrayPilot()
