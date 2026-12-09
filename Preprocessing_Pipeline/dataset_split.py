"""Leakage-safe, group-aware stratified splitting.

The unit of assignment is the split_group_id. In the pilot every group contributes exactly one representative,
but the code works on groups regardless, so related images (exact or near duplicates) can never be separated.
Group-level splitting does NOT establish patient-level independence: patient identifiers are unavailable.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

import config as C


def group_table(df):
    g = df.groupby('split_group_id')['label'].agg(['nunique', 'first', 'size'])
    if (g['nunique'] > 1).any():
        raise ValueError('a split group contains more than one class; resolve before splitting')
    return g.rename(columns={'first': 'label', 'size': 'n_images'})


def holdout_split(df, seed=C.RANDOM_SEED, fr=C.SPLIT_FRACTIONS):
    """70/15/15 train/validation/test at group level, stratified by class."""
    g = group_table(df)
    ids, y = g.index.values, g.label.values
    dev, test = train_test_split(ids, test_size=fr['test'], stratify=y, random_state=seed)
    gy = g.loc[dev, 'label'].values
    val_frac = fr['validation'] / (fr['train'] + fr['validation'])
    train, val = train_test_split(dev, test_size=val_frac, stratify=gy, random_state=seed)
    assign = {**{i: 'train' for i in train}, **{i: 'validation' for i in val}, **{i: 'test' for i in test}}
    out = df[['record_id', 'label', 'split_group_id']].copy()
    out['assigned_split'] = out.split_group_id.map(assign)
    out['random_seed'] = seed
    return out


def repeated_group_cv(df_dev, seed=C.RANDOM_SEED, k=C.CV_FOLDS, repeats=C.CV_REPEATS):
    """Repeated stratified group k-fold on the development pool (train + validation; the test set is excluded)."""
    rows = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + r)
        for f, (_, te) in enumerate(cv.split(df_dev, df_dev.label, df_dev.split_group_id)):
            for i in te:
                rows.append({'record_id': df_dev.record_id.iloc[i], 'split_group_id': df_dev.split_group_id.iloc[i],
                             'label': df_dev.label.iloc[i], 'repeat': r, 'fold': f, 'cv_seed': seed + r})
    return pd.DataFrame(rows)


def class_weights(labels):
    """'Balanced' weights n / (k * n_c) on the training split, for an optional weighted loss later."""
    vc = pd.Series(labels).value_counts()
    return {c: float(len(labels) / (len(vc) * vc[c])) for c in vc.index}


def wilson_ci(p, n, z=1.96):
    """95 % Wilson interval half-width for a proportion; used to show test-set precision."""
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
