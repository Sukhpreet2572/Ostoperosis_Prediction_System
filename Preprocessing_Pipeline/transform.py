"""The single preprocessing transform used for training AND inference.

preprocess_image(path) -> dict of uint8 224x224 arrays, one per variant:
  knee_crop        PRIMARY: grayscale -> uniform-border trim -> joint-centred crop -> proportional resize
                   (INTER_AREA) -> robust 1-99 % window on content -> constant-value padding to 224x224
  full_image       ablation: same, without the anatomical crop
  knee_crop_raw    comparison: primary geometry, no intensity normalisation
  knee_crop_clahe  comparison: primary + CLAHE
Orientation: no rotation or flip is applied (no verified orientation problem exists in the pilot; see report).
"""
import numpy as np

import config as C
import image_preprocessing as IP
import anatomical_cropping as AC
import normalization as N


def _finish(region, normalise=True, post=None):
    """Resize proportionally, normalise the content only, then pad."""
    canvas, mask, info = IP.letterbox(region, C.TARGET_SIZE, C.PAD_VALUE)
    content = canvas[mask].reshape(info['resized_h'], info['resized_w'])
    lo = hi = np.nan
    if normalise:
        content, lo, hi = N.robust_window(content)
        if post is not None:
            content = post(content)
    out = np.full((C.TARGET_SIZE, C.TARGET_SIZE), C.PAD_VALUE, np.uint8)
    out[info['pad_top']:info['pad_top'] + info['resized_h'], info['pad_left']:info['pad_left'] + info['resized_w']] = content
    info.update(norm_low=lo, norm_high=hi)
    return out, info


def preprocess_array(gray, crop_override=None):
    trimmed, trim = IP.trim_uniform_borders(gray)
    crop, rec = AC.knee_crop(trimmed, override=crop_override)
    out = {}
    out['knee_crop'], info_c = _finish(crop)
    out['full_image'], info_f = _finish(trimmed)
    out['knee_crop_raw'], _ = _finish(crop, normalise=False)
    out['knee_crop_clahe'], _ = _finish(crop, post=N.clahe)
    meta = {'trim_top': trim[0], 'trim_bottom': trim[1], 'trim_left': trim[2], 'trim_right': trim[3],
            'trimmed_w': trimmed.shape[1], 'trimmed_h': trimmed.shape[0], **rec,
            **{f'crop_{k}': v for k, v in info_c.items()}, **{f'full_{k}': v for k, v in info_f.items()},
            'intermediate_crop': crop, 'intermediate_gray': gray}
    return out, meta


def preprocess_image(path, crop_override=None):
    im, info = IP.load_image(path)
    gray = IP.to_grayscale(im)
    out, meta = preprocess_array(gray, crop_override)
    meta.update({f'src_{k}': v for k, v in info.items()})
    meta['channel_difference'] = IP.channel_difference(im)
    meta['source_image'] = im
    return out, meta
