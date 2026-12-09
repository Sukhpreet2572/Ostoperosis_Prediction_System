"""Image quality control. Every metric is descriptive; flags send an image to manual review and never exclude it."""
import numpy as np
import cv2
from PIL import Image

import config as C


def _small(g, side=512):
    s = side / max(g.shape)
    return cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA), s


def marker_candidates(g):
    """Heuristic detector for burned-in laterality markers (bright square label patches, e.g. 'L' / 'R').
    Small compact objects much brighter than their surroundings are isolated with a white top-hat filter, then kept
    if square-ish, solid and uniformly bright. Checked on 15 images by eye: 7 of 9 visible markers found, no false
    positives in 6 marker-free images. It is a screening count, not a verified annotation.
    Returns boxes (x0, y0, x1, y1) in full-resolution coordinates."""
    from scipy import ndimage as ndi
    sm, s = _small(g)
    th = cv2.morphologyEx(sm, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 41)))
    b = (th > 55) & (sm > 150)
    b = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    b = ndi.binary_fill_holes(b).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 6 <= w <= 40 and 6 <= h <= 40 and 0.6 <= w / h <= 1.6 and a / (w * h) >= 0.7 and sm[y:y + h, x:x + w].std() < 60:
            out.append((x / s, y / s, (x + w) / s, (y + h) / s))
    return out


def quality_metrics(path, gray, meta):
    """Metrics on the stored image (grayscale version) plus geometry of the crop."""
    H, W = gray.shape
    sm, _ = _small(gray)
    fg = sm > 15
    lap = cv2.Laplacian(sm, cv2.CV_64F)
    marks = marker_candidates(gray)
    tx, ty = meta['trim_left'], meta['trim_top']
    in_crop = 0
    for (a, b, c, d) in marks:
        cx, cy = (a + c) / 2 - tx, (b + d) / 2 - ty
        if meta['crop_x0'] <= cx <= meta['crop_x1'] and meta['crop_y0'] <= cy <= meta['crop_y1']:
            in_crop += 1
    return {
        'readable': True,
        'width': W, 'height': H, 'aspect_ratio': W / H,
        'orientation': 'portrait' if H > W * 1.05 else ('landscape' if W > H * 1.05 else 'square'),
        'brightness_mean': float(gray.mean()), 'contrast_std': float(gray.std()),
        'content_brightness_mean': float(sm[fg].mean()) if fg.any() else np.nan,
        'content_contrast_std': float(sm[fg].std()) if fg.any() else np.nan,
        'sharpness_laplacian_var': float(lap.var()),
        'saturated_white_frac': float((gray >= 250).mean()), 'black_frac': float((gray <= 5).mean()),
        'border_trim_frac_max': max(meta['trim_top'] / H, meta['trim_bottom'] / H, meta['trim_left'] / W, meta['trim_right'] / W),
        'marker_candidates': len(marks), 'marker_candidates_in_crop': in_crop,
    }


def verify_decode(path):
    """Full decode with PIL verify() and a second load; returns (ok, message)."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return True, ''
    except Exception as e:                       # noqa: BLE001 - report any decoder failure
        return False, f'{type(e).__name__}: {e}'


def add_flags(q):
    """Flags relative to the pilot's own distribution (2nd/98th percentiles) and to fixed geometric limits."""
    f = {i: [] for i in q.index}
    lo_b, hi_b = q.content_brightness_mean.quantile([.02, .98])
    lo_c = q.content_contrast_std.quantile(.02)
    lo_s = q.sharpness_laplacian_var.quantile(.02)
    for i, r in q.iterrows():
        if not r.readable: f[i].append('unreadable/corrupt')
        if r.exif_orientation not in (0, 1): f[i].append(f'EXIF orientation tag {r.exif_orientation}')
        if r.content_brightness_mean < lo_b: f[i].append('very dark (pilot 2nd percentile)')
        if r.content_brightness_mean > hi_b: f[i].append('very bright (pilot 98th percentile)')
        if r.content_contrast_std < lo_c: f[i].append('low contrast (pilot 2nd percentile)')
        if r.sharpness_laplacian_var < lo_s: f[i].append('low sharpness (pilot 2nd percentile)')
        if r.border_trim_frac_max > 0.25: f[i].append('large uniform border (>25 % of a side)')
        if not r.crop_used: f[i].append('knee crop not used: ' + r.crop_method)
        if r.channel_difference > 1.0: f[i].append('colour channels differ (not pure grayscale)')
        if bool(r.bias_review_flag): f[i].append('flagged in bias analysis: ' + str(r.bias_review_reason))
    q['qc_flags'] = [('; '.join(f[i])) for i in q.index]
    q['manual_review_required'] = q.qc_flags != ''
    return q
