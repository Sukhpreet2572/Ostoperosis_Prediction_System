"""Loading, grayscale conversion, uniform-border trimming and aspect-preserving letterboxing.
No function here writes to or modifies a source file."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps

import config as C


def load_image(path):
    """Read a JPG/JPEG/PNG file read-only. Returns (PIL image as stored, info dict)."""
    path = Path(path)
    with Image.open(path) as im:
        im.load()                                   # full decode; raises on truncated/corrupt data
        info = {'format': im.format, 'mode': im.mode, 'width': im.width, 'height': im.height,
                'exif_orientation': int(im.getexif().get(0x0112, 1) or 1)}
        return im.copy(), info


def to_grayscale(im):
    """Single-channel 8-bit luminance (ITU-R 601-2 luma, PIL 'L'). Images already in L are returned unchanged.
    EXIF orientation is deliberately NOT applied: no pilot image carries a non-default orientation tag
    (checked in image_quality.py), and rotation is applied only to verified problems."""
    if im.mode == 'L':
        return np.asarray(im, dtype=np.uint8).copy()
    if im.mode not in ('RGB', 'RGBA', 'P', 'LA', 'I;16', 'I'):
        raise ValueError(f'unsupported mode {im.mode}')
    if im.mode in ('I;16', 'I'):
        a = np.asarray(im, dtype=np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1) * 255
        return a.round().astype(np.uint8)
    return np.asarray(im.convert('RGB').convert('L'), dtype=np.uint8).copy()


def channel_difference(im):
    """Mean absolute difference between colour channels (0 for true grayscale stored as RGB)."""
    if im.mode != 'RGB':
        return 0.0
    a = np.asarray(im, dtype=np.int16)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) / 2


def _uniform(line):
    """A border line: at least BORDER_TRIM_PURITY of its pixels are near-black, or at least that share near-white
    (tolerates small burned-in marks on export padding; anatomy never meets this criterion)."""
    n = line.size
    return (np.count_nonzero(line < C.BORDER_TRIM_DARK) >= C.BORDER_TRIM_PURITY * n or
            np.count_nonzero(line > C.BORDER_TRIM_BRIGHT) >= C.BORDER_TRIM_PURITY * n)


def trim_uniform_borders(g):
    """Remove outer rows/columns that are uniform black or uniform white (scanner/export padding).
    Anatomy is never uniform, so this cannot remove bone. Returns (trimmed array, (top, bottom, left, right))."""
    H, W = g.shape
    lim_h, lim_w = int(H * C.BORDER_TRIM_MAX_FRAC), int(W * C.BORDER_TRIM_MAX_FRAC)
    t = 0
    while t < lim_h and _uniform(g[t]): t += 1
    b = 0
    while b < lim_h and _uniform(g[H - 1 - b]): b += 1
    l = 0
    while l < lim_w and _uniform(g[t:H - b, l]): l += 1
    r = 0
    while r < lim_w and _uniform(g[t:H - b, W - 1 - r]): r += 1
    return g[t:H - b, l:W - r], (t, b, l, r)


def letterbox(g, size=C.TARGET_SIZE, pad_value=C.PAD_VALUE):
    """Resize proportionally so the longer side equals `size`, then pad to a square canvas.
    Returns (canvas uint8, content mask bool, info dict). Never stretches: one scale factor for both axes."""
    h, w = g.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC
    r = cv2.resize(g, (nw, nh), interpolation=interp)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size), pad_value, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = r
    mask = np.zeros((size, size), bool); mask[top:top + nh, left:left + nw] = True
    return canvas, mask, {'scale': scale, 'resized_w': nw, 'resized_h': nh, 'pad_top': top, 'pad_left': left,
                          'pad_bottom': size - nh - top, 'pad_right': size - nw - left,
                          'upscaled': scale > 1, 'aspect_in': w / h, 'aspect_out': nw / nh}


def to_three_channel(g):
    """Replicate the grayscale plane to 3 identical channels (for ImageNet-pretrained ResNet-50)."""
    return np.repeat(g[..., None], 3, axis=2)
