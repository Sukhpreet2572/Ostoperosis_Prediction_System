"""Knee-joint localisation and square region-of-interest crop for single-knee AP radiographs.

Method (deterministic, no learned model):
1. Work on a copy reduced to DETECT_LONG_SIDE pixels on the long side, lightly blurred.
2. Bone mask = pixels brighter than the 60th percentile of the non-background pixels, cleaned by a
   morphological opening (removes small markers and text) and restricted to the largest connected components.
3. Per-row bone extent (leftmost to rightmost bone pixel). The femoral condyles and tibial plateau are the
   widest part of the knee, so the smoothed extent profile peaks near the joint line.
4. Refinement: within +/- 8 % of the image height around that peak, the joint line is the row with the
   lowest mean intensity inside the bone span (the radiolucent joint space).
5. Square crop centred on the joint line and on the bone centre, side = CROP_SIDE_FACTOR x condylar width,
   shifted (not shrunk) to stay inside the image; if the image is smaller than the side in one direction the
   crop is limited by the image and becomes rectangular (letterboxing later keeps the aspect ratio).
Plausibility checks decide whether the crop is used; otherwise the caller falls back to the full image.
"""
import numpy as np
import cv2

import config as C


def valley_response(sm, ks=(2, 4, 7)):
    """Horizontal dark-valley response: how much darker a pixel is than BOTH the pixels k rows above and below.
    The knee joint space is a long horizontal valley; vertical bone shafts give no response."""
    f = sm.astype(np.float32)
    best = np.zeros_like(f)
    for k in ks:
        up = np.roll(f, k, 0); dn = np.roll(f, -k, 0)
        v = np.minimum(up, dn) - f
        v[:k] = 0; v[-k:] = 0
        best = np.maximum(best, v)
    return best


def detect_joint(g):
    H, W = g.shape
    s = C.DETECT_LONG_SIDE / max(H, W)
    sm = cv2.resize(g, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), 1.2)
    h, w = sm.shape
    fg = sm > max(15, np.percentile(sm, 5) + 8)
    if fg.sum() < 0.05 * sm.size:
        return {'ok': False, 'reason': 'too little foreground'}
    # bone-level pixels only (valleys in soft tissue or at the skin line are ignored)
    bright = sm > np.percentile(sm[fg], 50)
    bright = cv2.erode(fg.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & cv2.dilate(bright.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    V = valley_response(sm)
    V = np.where(bright & (V > 4), V, 0)
    # horizontal coherence: a joint space is long, so smooth along rows strongly and across rows weakly
    Vs = cv2.blur(V, (max(3, w // 12), 3))
    prof = Vs.sum(1)
    margin = round(h * C.CROP_JOINT_MARGIN_FRAC)
    prof[:margin] = 0; prof[h - margin:] = 0
    y = int(np.argmax(prof))
    if prof[y] <= 0:
        return {'ok': False, 'reason': 'no horizontal joint-space valley found'}
    # second-best peak at least 10 % of height away, for a confidence ratio
    q = prof.copy(); q[max(0, y - h // 10):y + h // 10] = 0
    ratio = float(prof[y] / max(q.max(), 1e-6))
    band = V[max(0, y - 3):y + 4]
    cols = np.where(band.max(0) > 0)[0]
    if len(cols) < 5:
        return {'ok': False, 'reason': 'joint-space valley too short'}
    vx0, vx1 = np.percentile(cols, 3), np.percentile(cols, 97)
    vcx = (vx0 + vx1) / 2
    # condylar width from the intensity profile of a band just above the joint line (femoral condyles):
    # walk outwards from the joint centre until the profile falls below the bone/soft-tissue midpoint
    b0, b1 = max(0, y - round(h * 0.06)), max(1, y - round(h * 0.01))
    P = np.median(sm[b0:b1].astype(np.float32), axis=0)
    P = np.convolve(P, np.ones(5) / 5, mode='same')
    fgc = np.where(fg[b0:b1].mean(0) > 0.5)[0]
    c = int(np.clip(round(vcx), 0, w - 1))
    lo_c, hi_c = max(0, c - round(w * 0.08)), min(w, c + round(w * 0.08) + 1)
    peak = float(np.percentile(P[lo_c:hi_c], 90))
    tissue = float(np.percentile(P[fgc], 10)) if len(fgc) else 0.0
    thr = (peak + tissue) / 2
    # bone run containing the joint centre, bridging gaps (e.g. the darker intercondylar notch) up to 12 % of width
    on = (P >= thr).astype(np.uint8)
    gap = max(3, round(w * 0.12)) | 1
    on = cv2.morphologyEx(on.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)).ravel().astype(bool)
    xl = xr = c
    if on[c]:
        while xl > 0 and on[xl - 1]: xl -= 1
        while xr < w - 1 and on[xr + 1]: xr += 1
    cond_w = float(xr - xl + 1); valley_w = float(vx1 - vx0)
    # use the condylar profile unless it is clearly inconsistent with the joint-space span
    if valley_w > 0 and (cond_w < 0.8 * valley_w or cond_w > 2.0 * valley_w):
        jw, x0, x1, width_src = valley_w * 1.15, vx0, vx1, 'joint-space span x 1.15'
    else:
        jw, x0, x1, width_src = cond_w, xl, xr, 'condylar intensity profile'
    cw_frac = jw / w
    reasons = []
    if not (C.CROP_MIN_CONDYLE_FRAC <= cw_frac <= C.CROP_MAX_CONDYLE_FRAC):
        reasons.append(f'joint width {cw_frac:.2f} of image width implausible')
    if ratio < C.CROP_MIN_PEAK_RATIO:
        reasons.append(f'joint line ambiguous (peak ratio {ratio:.2f})')
    inv = 1 / s
    # bone level for the edge test in crop_box (condylar band above, tibial band below the joint)
    b2, b3 = min(h - 1, y + round(h * 0.01)), min(h, y + round(h * 0.06))
    edge_profile = np.maximum(P, np.median(sm[b2:b3].astype(np.float32), axis=0)) if b3 > b2 else P
    return {'edge_profile': edge_profile, 'edge_thr': thr, 'det_scale': s,
            'ok': not reasons, 'reason': '; '.join(reasons), 'joint_y': y * inv, 'center_x': (x0 + x1) / 2 * inv,
            'condyle_width': jw * inv, 'condyle_frac': cw_frac, 'joint_y_frac': y / h, 'peak_ratio': ratio,
            'width_source': width_src, 'valley_width': valley_w * inv, 'profile_width': cond_w * inv}


def _cuts_bone(det, x0, x1):
    """True if either vertical crop edge still lies on bone (condyles above or tibial plateau below the joint)."""
    P, thr, s = det['edge_profile'], det['edge_thr'], det['det_scale']
    w = len(P)
    a, b = int(round(x0 * s)) + 1, int(round(x1 * s)) - 2
    left_bone = a > 1 and P[min(max(a, 0), w - 1)] >= thr
    right_bone = b < w - 2 and P[min(max(b, 0), w - 1)] >= thr
    return left_bone or right_bone


def crop_box(g, det):
    """Square box (x0, y0, x1, y1) in full-resolution coordinates, shifted to lie inside the image.
    The box is enlarged in 15 % steps while a side edge still cuts through bone, so the condyles and
    tibial plateau are never truncated by the crop."""
    H, W = g.shape
    side = C.CROP_SIDE_FACTOR * det['condyle_width']
    for _ in range(12):
        sw = min(side, W)
        x0 = min(max(0, det['center_x'] - sw / 2), W - sw)
        if not _cuts_bone(det, x0, x0 + sw) or side >= max(W, H):
            break
        side *= 1.15
    det['crop_enlarged'] = side / (C.CROP_SIDE_FACTOR * det['condyle_width'])
    sw, sh = min(side, W), min(side, H)
    x0 = det['center_x'] - sw / 2; y0 = det['joint_y'] - sh / 2
    x0 = min(max(0, x0), W - sw); y0 = min(max(0, y0), H - sh)
    x0, y0 = int(round(x0)), int(round(y0))
    return x0, y0, min(W, x0 + int(round(sw))), min(H, y0 + int(round(sh)))


def knee_crop(g, override=None):
    """Return (cropped array, record). `override` = 'full' forces the full-image fallback (visual-review decision)."""
    det = detect_joint(g)
    rec = {'crop_detected': det['ok'], 'crop_detect_note': det.get('reason', '')}
    for k in ['joint_y', 'center_x', 'condyle_width', 'condyle_frac', 'joint_y_frac', 'peak_ratio', 'width_source']:
        rec[k] = det.get(k, np.nan)
    if override == 'full':
        rec.update(crop_used=False, crop_method='full image (visual review: automatic crop rejected)')
    elif not det['ok']:
        rec.update(crop_used=False, crop_method='full image (automatic detection failed plausibility checks)')
    else:
        rec.update(crop_used=True, crop_method='automatic joint-centred crop')
    rec['crop_enlarged'] = 1.0
    if rec['crop_used']:
        x0, y0, x1, y1 = crop_box(g, det)
        rec['crop_enlarged'] = det['crop_enlarged']
    else:
        x0, y0, x1, y1 = 0, 0, g.shape[1], g.shape[0]
    rec.update(crop_x0=x0, crop_y0=y0, crop_x1=x1, crop_y1=y1, crop_w=x1 - x0, crop_h=y1 - y0,
               crop_area_frac=(x1 - x0) * (y1 - y0) / g.size)
    return g[y0:y1, x0:x1], rec
