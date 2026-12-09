"""Shared paths and helpers for Milestone 3 (ResNet-50 baseline experiments)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / 'Preprocessing_Results'
PIPE = ROOT / 'Preprocessing_Pipeline'
OUT = ROOT / 'ResNet50_Results'
FIG = OUT / 'figures'
CKPT = OUT / 'checkpoints'
RUNS = OUT / 'runs'
MARK = OUT / 'marker_masking'
MASKED_DIR = OUT / 'derived_inputs' / 'knee_crop_marker_masked'   # derived copies only; sources untouched

SPLIT_CSV = PRE / 'train_validation_test_split.csv'
CV_CSV = PRE / 'cv_folds_development_pool.csv'
LOCK_JSON = PRE / 'test_set_lock.json'
QUALITY_CSV = PRE / 'image_quality_report.csv'
MANIFEST_CSV = PRE / 'pilot_dataset_manifest.csv'

CLASSES = ['Normal', 'Osteoporosis']          # index 0 = Normal, index 1 = Osteoporosis (positive class)
POSITIVE = 'Osteoporosis'

for d in (OUT, FIG, CKPT, RUNS, MARK):
    d.mkdir(parents=True, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))
