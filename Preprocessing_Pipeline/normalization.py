"""Intensity normalisation.

Primary method (used for training and inference): robust per-image linear windowing.
The 1st and 99th percentiles of the image CONTENT (padding excluded) are mapped to 0 and 255, values outside are
clipped. It is a monotonic linear map: relative intensity order and trabecular texture are kept, only the window
changes. It removes exposure/brightness offsets between sources without equalising the histogram.

Comparison variant only: CLAHE (contrast-limited adaptive histogram equalisation) applied after the primary
step. It is written to a separate directory for ablation and is NOT the default, because local equalisation alters
the intensity relationships that may carry bone-density information.

ImageNet mean/std standardisation is applied later, at tensor time (dataset_loader.py), identically for all splits.
"""
import numpy as np
import cv2

import config as C


def robust_window(x, low=C.NORM_LOW_PCT, high=C.NORM_HIGH_PCT):
    """Linear percentile window to uint8. `x` is the content region only (uint8)."""
    lo, hi = np.percentile(x, [low, high])
    if hi - lo < 1:
        return x.copy(), float(lo), float(hi)
    y = (x.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(y, 0, 1) * 255).round().astype(np.uint8), float(lo), float(hi)


def clahe(x, clip=C.CLAHE_CLIP, tiles=C.CLAHE_TILES):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(x)
