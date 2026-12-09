"""Laterality-marker masking for the E3/E4 experiments.

Stage `detect`:
  1. Re-runs the frozen preprocessing transform on every pilot source image (read-only) and confirms the result is
     bit-identical to the stored knee_crop PNG, so the geometry used for mapping is exactly the one that made the image.
  2. Runs the frozen source-level marker detector (Preprocessing_Pipeline.image_quality.marker_candidates) and maps its
     boxes into 224x224 knee-crop coordinates.
  3. Runs a deliberately more sensitive detector directly on the 224x224 crop, to surface markers the first one misses.
  4. Writes numbered review sheets. Every candidate is then accepted or rejected by visual review
     (marker_review_decisions.csv); missed markers can be added as reviewed manual boxes.
Stage `apply`:
  Applies the reviewed boxes with ONE rule for both classes: dilate box by MASK_MARGIN px, fill with OpenCV Telea
  inpainting, and write derived copies to derived_inputs/knee_crop_marker_masked/<class>/<id>.png. Sources are read only.
"""
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import common as K

sys.path.insert(0, str(K.PIPE))
import image_preprocessing as IP   # noqa: E402
import image_quality as IQ          # noqa: E402
import transform as T               # noqa: E402

MASK_MARGIN = 2
INPAINT_RADIUS = 5


def _font(sz):
    try:
        return ImageFont.truetype('arial.ttf', sz)
    except OSError:
        return ImageFont.load_default()


def sensitive_candidates(img):
    """Small, bright, compact blobs on the processed 224x224 crop (high recall, low precision; needs review)."""
    from scipy import ndimage as ndi
    th = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    b = ((th > 45) & (img > 140)).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    b = ndi.binary_fill_holes(b).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 3 <= w <= 30 and 3 <= h <= 30 and 0.4 <= w / h <= 2.5 and a / (w * h) >= 0.45:
            out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def _iou_overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy > 0


def detect():
    sp = pd.read_csv(K.SPLIT_CSV)
    man = pd.read_csv(K.MANIFEST_CSV).set_index('image_id')
    rows, mismatches = [], []
    for _, r in sp.iterrows():
        src = K.ROOT / man.loc[r.image_id, 'cleaned_file_path']
        im, _ = IP.load_image(src)
        gray = IP.to_grayscale(im)
        out, meta = T.preprocess_array(gray)
        stored = np.array(Image.open(K.PRE / r.path_knee_crop))
        if not np.array_equal(stored, out['knee_crop']):
            mismatches.append(r.image_id)
        s, pl, pt = meta['crop_scale'], meta['crop_pad_left'], meta['crop_pad_top']
        boxes = []
        for (a, b, c, d) in IQ.marker_candidates(gray):
            # source -> trimmed -> crop -> 224 canvas
            xa = (a - meta['trim_left'] - meta['crop_x0']) * s + pl; xc = (c - meta['trim_left'] - meta['crop_x0']) * s + pl
            ya = (b - meta['trim_top'] - meta['crop_y0']) * s + pt; yc = (d - meta['trim_top'] - meta['crop_y0']) * s + pt
            cx, cy = (xa + xc) / 2, (ya + yc) / 2
            if 0 <= cx < 224 and 0 <= cy < 224:
                boxes.append(('source_detector', max(0, int(np.floor(xa))), max(0, int(np.floor(ya))),
                              min(224, int(np.ceil(xc))), min(224, int(np.ceil(yc)))))
        for bx in sensitive_candidates(stored):
            if not any(_iou_overlap(bx, b_[1:]) for b_ in boxes):
                boxes.append(('sensitive_224', *bx))
        for k, b_ in enumerate(boxes):
            rows.append({'image_id': r.image_id, 'label': r['class'], 'assigned_split': r.assigned_split, 'candidate': k,
                         'source': b_[0], 'x0': b_[1], 'y0': b_[2], 'x1': b_[3], 'y1': b_[4]})
    cand = pd.DataFrame(rows, columns=['image_id', 'label', 'assigned_split', 'candidate', 'source', 'x0', 'y0', 'x1', 'y1'])
    cand.to_csv(K.MARK / 'marker_candidates.csv', index=False)
    print('mismatched re-derivations:', mismatches)
    print(cand.groupby(['label', 'source']).image_id.agg(['count', 'nunique']))
    review_sheets(sp, cand, 'review_sheet')
    return cand


def review_sheets(sp, boxes, stem, per_sheet=48, cols=8, tile=224, color_by_source=True, image_dir=None):
    """Contact sheets of all 276 crops at native 224 px, candidates drawn and numbered."""
    sp = sp.sort_values(['class', 'image_id']).reset_index(drop=True)
    f, fs = _font(13), _font(11)
    for sheet in range(int(np.ceil(len(sp) / per_sheet))):
        sub = sp.iloc[sheet * per_sheet:(sheet + 1) * per_sheet]
        rows_n = int(np.ceil(len(sub) / cols))
        canvas = Image.new('RGB', (cols * (tile + 6), rows_n * (tile + 22)), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for i, (_, r) in enumerate(sub.iterrows()):
            x, y = (i % cols) * (tile + 6), (i // cols) * (tile + 22)
            p = (image_dir / r['class'] / f'{r.image_id}.png') if image_dir else (K.PRE / r.path_knee_crop)
            canvas.paste(Image.open(p).convert('RGB'), (x, y + 18))
            d.text((x + 2, y + 2), f"{r.image_id} {r['class'][:4]}", fill=(0, 0, 0), font=f)
            for _, b in boxes[boxes.image_id == r.image_id].iterrows():
                col = (255, 40, 40) if (not color_by_source or b.source == 'source_detector') else (255, 200, 0)
                if b.source == 'manual_review':
                    col = (0, 200, 255)
                d.rectangle([x + b.x0 - 1, y + 18 + b.y0 - 1, x + b.x1, y + 18 + b.y1], outline=col, width=1)
                d.text((x + min(b.x1 + 1, tile - 12), y + 18 + max(0, b.y0 - 2)), str(int(b.candidate)), fill=col, font=fs)
        canvas.save(K.MARK / f'{stem}_{sheet + 1}.png')


def apply():
    sp = pd.read_csv(K.SPLIT_CSV)
    dec = pd.read_csv(K.MARK / 'marker_review_decisions.csv')
    acc = dec[dec.decision == 'marker'].copy()
    recs = []
    for _, r in sp.iterrows():
        img = np.array(Image.open(K.PRE / r.path_knee_crop))
        m = np.zeros_like(img, np.uint8)
        for _, b in acc[acc.image_id == r.image_id].iterrows():
            m[max(0, b.y0 - MASK_MARGIN):min(224, b.y1 + MASK_MARGIN), max(0, b.x0 - MASK_MARGIN):min(224, b.x1 + MASK_MARGIN)] = 1
        out = cv2.inpaint(img, m, INPAINT_RADIUS, cv2.INPAINT_TELEA) if m.any() else img.copy()
        d = K.MASKED_DIR / r['class']; d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(d / f'{r.image_id}.png', optimize=False)
        recs.append({'image_id': r.image_id, 'label': r['class'], 'assigned_split': r.assigned_split,
                     'n_markers_masked': int((acc.image_id == r.image_id).sum()), 'masked_pixels': int(m.sum()),
                     'masked_fraction': float(m.mean()), 'pixels_changed': int((out != img).sum())})
    R = pd.DataFrame(recs)
    R.to_csv(K.MARK / 'masking_log.csv', index=False)
    review_sheets(sp, acc, 'masked_check', image_dir=K.MASKED_DIR, color_by_source=False)
    print(R.groupby('label').agg(images=('image_id', 'size'), with_mask=('n_markers_masked', lambda s: int((s > 0).sum())),
                                 masked_frac_mean=('masked_fraction', 'mean')))


if __name__ == '__main__':
    {'detect': detect, 'apply': apply}[sys.argv[1]]()
