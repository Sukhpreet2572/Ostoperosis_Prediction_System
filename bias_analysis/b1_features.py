"""B1: read-only feature extraction for every retained image in Cleaned_Dataset/primary.
Computes view heuristic details, geometry, encoding, border, background and artefact proxies.
Writes Dataset_Bias_Analysis/_work/features.pkl. Never writes into Cleaned_Dataset/."""
from pathlib import Path
import sys, hashlib
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[1]
CLEAN = BASE / 'Cleaned_Dataset'
OUT = BASE / 'Dataset_Bias_Analysis'
WORK = OUT / '_work'
WORK.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(CLEAN / 'manifests' / 'cleaned_dataset_manifest.csv')

STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)


def jpeg_quality(im):
    """Approximate IJG quality from the luminance quantisation table (None for non-JPEG)."""
    q = getattr(im, 'quantization', None)
    if not q: return np.nan
    t = np.array(q[0], float)
    if len(t) != 64: return np.nan
    s = 100 * t.sum() / STD_LUMA.sum()  # IJG scale factor
    return float(np.clip((200 - s) / 2 if s <= 100 else 5000 / s, 1, 100))


def view_profile(g):
    """Column-intensity profile segments (same logic as cleaning/bilateral.py, richer output)."""
    t = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    prof = np.convolve(t[19:109].mean(0), np.ones(5) / 5, mode='same')
    lo, hi = np.percentile(prof, 3), np.percentile(prof, 97)
    if hi - lo < 5: return dict(n_segments=0, gap_depth=1.0, seg_width_ratio=np.nan, seg_coverage=0.0, view_auto='other_or_unclear')
    p = (prof - lo) / (hi - lo); on = p > .45
    segs, i = [], 0
    while i < 128:
        if on[i]:
            j = i
            while j < 128 and on[j]: j += 1
            segs.append([i, j]); i = j
        else: i += 1
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < 4: merged[-1][1] = s[1]
        else: merged.append(s)
    big = [s for s in merged if s[1] - s[0] >= 12]
    cov = sum(s[1] - s[0] for s in big) / 128
    if len(big) < 2:
        return dict(n_segments=len(big), gap_depth=1.0, seg_width_ratio=np.nan, seg_coverage=cov, view_auto='single_knee' if big else 'other_or_unclear')
    b2 = sorted(sorted(big, key=lambda s: s[1] - s[0], reverse=True)[:2])
    gap = p[b2[0][1]:b2[1][0]]; depth = float(gap.min()) if len(gap) else 1.0
    w0, w1 = b2[0][1] - b2[0][0], b2[1][1] - b2[1][0]; wr = min(w0, w1) / max(w0, w1)
    view = 'bilateral' if depth < .3 and wr > .4 else 'single_knee'
    return dict(n_segments=len(big), gap_depth=depth, seg_width_ratio=wr, seg_coverage=cov, view_auto=view)


def auto_confidence(r):
    if r['view_auto'] == 'other_or_unclear': return 'low'
    if r['view_auto'] == 'bilateral':
        return 'high' if r['gap_depth'] < .15 and r['seg_width_ratio'] > .6 else 'medium'
    # single
    if r['n_segments'] <= 1: return 'high'
    return 'medium' if r['gap_depth'] >= .45 else 'low'


rows = []
for n, m in enumerate(man.itertuples()):
    p = BASE / m.cleaned_path
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == m.sha256, p
    with Image.open(p) as im:
        im.load()
        r = dict(record_id=m.record_id, fmt=im.format, mode=im.mode, jpeg_quality=jpeg_quality(im),
                 dpi=str(im.info.get('dpi', '')), has_exif=bool(im.getexif()), has_icc=bool(im.info.get('icc_profile')),
                 progressive=bool(im.info.get('progressive') or im.info.get('progression')))
        arr = np.asarray(im.convert('RGB'), dtype=np.int16)
        r['color_channel_diff'] = float(np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean())
        g = np.asarray(ImageOps.grayscale(im), dtype=np.uint8)
    h, w = g.shape
    r.update(view_profile(g))
    r['view_auto_confidence'] = auto_confidence(r)
    # intensity / background
    r['zero_frac'] = float((g == 0).mean()); r['white_frac'] = float((g == 255).mean())
    r['p05'] = float(np.percentile(g, 5)); r['p50'] = float(np.percentile(g, 50)); r['p95'] = float(np.percentile(g, 95))
    k = max(2, int(.05 * min(h, w)))
    corners = np.concatenate([g[:k, :k].ravel(), g[:k, -k:].ravel(), g[-k:, :k].ravel(), g[-k:, -k:].ravel()])
    r['corner_mean'] = float(corners.mean()); r['corner_std'] = float(corners.std())
    bg = g[g <= np.percentile(g, 10)]
    r['background_noise_std'] = float(bg.std())
    # uniform border bands (rows/cols with std < 3 from each edge)
    def band(lines, L):
        c = 0
        for ln in lines:
            if ln.std() < 3: c += 1
            else: break
        return c / L
    bt = band((g[i] for i in range(h // 3)), h); bb = band((g[h - 1 - i] for i in range(h // 3)), h)
    bl = band((g[:, j] for j in range(w // 3)), w); br = band((g[:, w - 1 - j] for j in range(w // 3)), w)
    r.update(border_top=bt, border_bottom=bb, border_left=bl, border_right=br, border_max=max(bt, bb, bl, br),
             border_sides=int(sum(x >= .01 for x in (bt, bb, bl, br))))
    edge = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    r['edge_mean'] = float(edge.mean())
    r['border_colour'] = 'none' if r['border_max'] < .01 else ('black' if edge.mean() < 40 else ('white' if edge.mean() > 215 else 'grey'))
    # small saturated objects (burned-in letters, markers, calibration discs) - proxy only
    s = 512 / max(h, w)
    gs = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else g
    thr = (gs >= 235).astype(np.uint8)
    nlab, lab, st, _ = cv2.connectedComponentsWithStats(thr, 8)
    area = gs.size
    small = [(st[i, 4], st[i, 2], st[i, 3]) for i in range(1, nlab) if 0.0002 * area <= st[i, 4] <= 0.01 * area]
    r['bright_small_objects'] = len(small)
    r['round_bright_objects'] = int(sum(1 for a, bw, bh in small if .75 < bw / max(bh, 1) < 1.33 and a / (bw * bh) > .65))
    # sharpness
    r['laplacian_var_512'] = float(cv2.Laplacian(gs, cv2.CV_32F).var())
    r['thumb'] = cv2.resize(g, (160, int(160 * min(h / w, 2.2))) if w >= h else (int(160 * max(w / h, .45)), 160), interpolation=cv2.INTER_AREA)
    rows.append(r)
    if n % 200 == 0: print(n, file=sys.stderr)
F = man.merge(pd.DataFrame(rows), on='record_id')
F.to_pickle(WORK / 'features.pkl')
print(len(F), F.view_auto.value_counts().to_dict(), F.view_auto_confidence.value_counts().to_dict())
