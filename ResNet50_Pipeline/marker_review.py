"""Records the visual review of laterality-marker candidates (all 276 knee crops inspected on review_src_*.png and
zoom_*.png) and builds marker_review_decisions.csv.

Review outcome (reviewer: Claude, visual inspection of every 224x224 crop; NOT a radiologist annotation):
  * source-level detector boxes are accepted, except 7 small boxes on the tibial plateau, which are bone, not markers;
  * 23 markers the detector missed (mostly letters cut by the crop edge) are added as manual boxes. Each rough box is
    tightened to the bright pixels it contains, so the mask follows the marker, not the reviewer's rough rectangle;
  * IMG_0133 shows an elongated radiopaque object in the soft tissue below the joint. It is not a laterality marker and
    is not masked (recorded as 'other_object_not_masked');
  * IMG_0587: only the 'R' letter is masked; the large bright rectangle in the same image is part of the exposure
    field / collimation and is left unchanged.
"""
import numpy as np
import pandas as pd
from PIL import Image

import common as K

REJECT = {('IMG_0027', 0), ('IMG_0054', 0), ('IMG_0063', 1), ('IMG_0107', 1), ('IMG_0111', 1), ('IMG_0139', 1),
          ('IMG_0149', 1)}

# rough reviewer boxes (x0, y0, x1, y1) in 224x224 knee-crop coordinates
MANUAL = {
    'IMG_0006': (88, 198, 118, 224), 'IMG_0012': (0, 0, 8, 16), 'IMG_0019': (12, 0, 34, 6), 'IMG_0021': (0, 56, 8, 92),
    'IMG_0042': (158, 0, 186, 7), 'IMG_0062': (174, 0, 199, 8), 'IMG_0064': (210, 38, 224, 70),
    'IMG_0066': (210, 0, 224, 28), 'IMG_0067': (214, 56, 224, 90), 'IMG_0110': (18, 0, 48, 17),
    'IMG_0121': (82, 196, 112, 224), 'IMG_0135': (24, 0, 53, 12), 'IMG_0144': (0, 29, 16, 66),
    'IMG_0145': (18, 0, 48, 21), 'IMG_0146': (11, 2, 40, 33), 'IMG_0155': (114, 185, 142, 215),
    'IMG_0533': (6, 0, 30, 7), 'IMG_0536': (3, 0, 33, 10), 'IMG_0538': (9, 0, 37, 13), 'IMG_0575': (184, 0, 208, 10),
    'IMG_0587': (50, 7, 67, 25), 'IMG_0588': (17, 0, 45, 9), 'IMG_0591': (0, 0, 30, 15),
}
OTHER = {'IMG_0133': 'elongated radiopaque object in soft tissue (not a laterality marker); not masked'}


def tighten(img, box, pad=1):
    """Shrink a rough box to the bright marker pixels inside it (threshold halfway between region min and max, >=150)."""
    x0, y0, x1, y1 = box
    reg = img[y0:y1, x0:x1].astype(int)
    thr = max(150, (reg.min() + reg.max()) / 2)
    ys, xs = np.nonzero(reg >= thr)
    if len(xs) < 4:
        return box, False
    return (max(0, x0 + xs.min() - pad), max(0, y0 + ys.min() - pad), min(224, x0 + xs.max() + 1 + pad),
            min(224, y0 + ys.max() + 1 + pad)), True


def build():
    sp = pd.read_csv(K.SPLIT_CSV).set_index('image_id')
    c = pd.read_csv(K.MARK / 'marker_candidates.csv')
    rows = []
    for _, r in c[c.source == 'source_detector'].iterrows():
        rej = (r.image_id, r.candidate) in REJECT
        rows.append({**r.to_dict(), 'decision': 'not_marker' if rej else 'marker',
                     'note': 'small bright spot on tibial plateau (bone), rejected on review' if rej else 'accepted on review'})
    for i, box in MANUAL.items():
        img = np.array(Image.open(K.PRE / sp.loc[i, 'path_knee_crop']))
        tb, ok = tighten(img, box)
        rows.append({'image_id': i, 'label': sp.loc[i, 'class'], 'assigned_split': sp.loc[i, 'assigned_split'],
                     'candidate': 9, 'source': 'manual_review', 'x0': tb[0], 'y0': tb[1], 'x1': tb[2], 'y1': tb[3],
                     'decision': 'marker', 'note': f'missed by detector; rough box {box} ' + ('tightened to bright pixels' if ok else 'kept')})
    for i, note in OTHER.items():
        rows.append({'image_id': i, 'label': sp.loc[i, 'class'], 'assigned_split': sp.loc[i, 'assigned_split'],
                     'candidate': -1, 'source': 'manual_review', 'x0': -1, 'y0': -1, 'x1': -1, 'y1': -1,
                     'decision': 'other_object_not_masked', 'note': note})
    D = pd.DataFrame(rows)
    D.to_csv(K.MARK / 'marker_review_decisions.csv', index=False)
    m = D[D.decision == 'marker']
    per = m.groupby('label').image_id.nunique()
    n = sp.groupby('class').size()
    print(D.groupby(['source', 'decision']).size())
    print('images with a reviewed marker in the crop:', {k: f'{per.get(k, 0)}/{n[k]} ({100 * per.get(k, 0) / n[k]:.1f}%)' for k in n.index})


if __name__ == '__main__':
    build()
