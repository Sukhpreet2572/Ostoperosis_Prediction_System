"""Central configuration for the two-class pilot preprocessing pipeline.

Every parameter that affects the pixels written to disk lives here, so training-time and
inference-time preprocessing read the same values (see preprocessing.py for the frozen copy).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- inputs (read-only) ----
CLEANED_DIR = PROJECT_ROOT / 'Cleaned_Dataset'
CLEANED_MANIFEST = CLEANED_DIR / 'manifests' / 'cleaned_dataset_manifest.csv'
CROSS_CLASS_CONFLICTS = CLEANED_DIR / 'manifests' / 'cross_class_conflicts.csv'
EXCLUDED_IMAGES = CLEANED_DIR / 'manifests' / 'excluded_images.csv'
BIAS_DIR = PROJECT_ROOT / 'Dataset_Bias_Analysis'
SINGLE_KNEE_SUBSET = BIAS_DIR / 'single_knee_subset.csv'
PRESENTATION_MANIFEST = BIAS_DIR / 'image_presentation_manifest.csv'
SUBSET_FEASIBILITY = BIAS_DIR / 'subset_feasibility.csv'

# ---- outputs ----
RESULTS_DIR = PROJECT_ROOT / 'Preprocessing_Results'
PROCESSED_DIR = RESULTS_DIR / 'processed'
WORK_DIR = RESULTS_DIR / '_work'

# ---- pilot definition ----
PILOT_CLASSES = ['Normal', 'Osteoporosis']          # Osteopenia deliberately excluded from the pilot
EXPECTED_COUNTS = {'Normal': 155, 'Osteoporosis': 121}

# ---- preprocessing parameters ----
TARGET_SIZE = 224               # final square canvas (pixels)
PAD_VALUE = 0                   # constant background for letterbox padding (black, the usual X-ray background)
RESIZE_INTERPOLATION = 'INTER_AREA'   # downsampling; every pilot image is reduced, never enlarged (checked in validation)
BORDER_TRIM_PURITY = 0.97       # a border row/column is trimmed only if >= 97 % of its pixels are ...
BORDER_TRIM_DARK = 12           # ... and nearly black (mean below this)
BORDER_TRIM_BRIGHT = 243        # ... or nearly white (mean above this)
BORDER_TRIM_MAX_FRAC = 0.35     # never trim more than this fraction from any side
NORM_LOW_PCT = 1.0              # robust per-image intensity window, computed on image content only (not padding)
NORM_HIGH_PCT = 99.0
CLAHE_CLIP = 2.0                # comparison variant only, not the primary pipeline
CLAHE_TILES = 8

# ---- knee region of interest ----
DETECT_LONG_SIDE = 512          # working resolution for joint detection
CROP_SIDE_FACTOR = 1.6          # square crop side = factor x condylar width at the joint line
CROP_MIN_CONDYLE_FRAC = 0.08    # plausibility limits for the detected condylar width (fraction of image width)
CROP_MAX_CONDYLE_FRAC = 0.98
CROP_JOINT_MARGIN_FRAC = 0.06   # joint line must not lie this close to the top or bottom edge
CROP_MIN_PEAK_RATIO = 1.15      # joint-line peak must exceed the next-best candidate by this factor

# ---- ImageNet statistics, applied only at tensor time (PyTorch transforms) ----
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---- splitting ----
RANDOM_SEED = 42
SPLIT_FRACTIONS = {'train': 0.70, 'validation': 0.15, 'test': 0.15}
CV_FOLDS = 5
CV_REPEATS = 5
