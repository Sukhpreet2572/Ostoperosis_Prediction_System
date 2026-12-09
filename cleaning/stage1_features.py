"""Stage 1: read-only snapshot of the original dataset + per-image features.

Originals are opened read-only; nothing is written inside the dataset folder.
Output: Cleaned_Dataset/_work/features.pkl and original_snapshot.csv
"""
from pathlib import Path
import hashlib, sys, re
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
from scipy.fft import dctn

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'archive (4)' / 'OS Collected Data'
OUT = BASE / 'Cleaned_Dataset'
WORK = BASE / 'cleaning' / '_work'
WORK.mkdir(parents=True, exist_ok=True)
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']


def natkey(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]


def p_hash(im):  # identical to dataset_analysis.py so the 3,388 pairs are reproducible
    a = np.asarray(ImageOps.grayscale(im).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    d = dctn(a, type=2, norm='ortho')[:8, :8]; med = np.median(d.ravel()[1:])
    return ''.join('1' if x > med else '0' for x in d.ravel())


def border_stats(g):
    """Width (fraction of dimension) of near-uniform bands at each edge."""
    h, w = g.shape
    out = {}
    def run(lines):
        n = 0
        for ln in lines:
            if ln.std() < 3.0: n += 1
            else: break
        return n
    out['border_top'] = run(g[i] for i in range(h // 3)) / h
    out['border_bottom'] = run(g[h - 1 - i] for i in range(h // 3)) / h
    out['border_left'] = run(g[:, j] for j in range(w // 3)) / w
    out['border_right'] = run(g[:, w - 1 - j] for j in range(w // 3)) / w
    return out


def bilateral_score(g):
    """Heuristic: two bright bone columns separated by a darker central gap.
    Returns valley/peak ratio of the smoothed column profile of the central band
    (low ratio -> two separate knees). Heuristic only; validated visually."""
    h, w = g.shape
    s = cv2.resize(g, (256, max(8, int(256 * h / w))), interpolation=cv2.INTER_AREA).astype(np.float32)
    hh = s.shape[0]
    band = s[int(hh * .2):int(hh * .8)]
    prof = band.mean(0)
    prof = np.convolve(prof, np.ones(9) / 9, mode='same')
    base = np.percentile(prof, 5)
    p = prof - base
    lp = p[int(256 * .08):128].max(); rp = p[128:int(256 * .92)].max()
    valley = p[int(256 * .38):int(256 * .62)].min()
    peak = min(lp, rp)
    return float(valley / peak) if peak > 1 else 1.0


rows = []
for c in CLASSES:
    for p in sorted((DATA / c).iterdir(), key=lambda q: natkey(q.name)):
        if not p.is_file():
            continue
        st = p.stat(); raw = p.read_bytes()
        r = {'class': c, 'filename': p.name, 'source_path': str(p), 'size_bytes': st.st_size,
             'mtime_ns': st.st_mtime_ns, 'sha256': hashlib.sha256(raw).hexdigest(), 'readable': False, 'error': ''}
        try:
            with Image.open(p) as im:
                im.load()
                r.update(width=im.size[0], height=im.size[1], mode=im.mode, format=im.format,
                         dpi=str(im.info.get('dpi', '')), has_exif=bool(im.getexif()))
                r['phash'] = p_hash(im)
                g = np.asarray(ImageOps.grayscale(im), dtype=np.uint8)
            r['readable'] = True
            r['brightness_mean'] = float(g.mean()); r['contrast_std'] = float(g.std())
            r['dark_frac'] = float((g < 10).mean()); r['sat_frac'] = float((g > 245).mean())
            r.update(border_stats(g))
            r['bilateral_ratio'] = bilateral_score(g)
            r['thumb'] = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)
        except Exception as e:
            r['error'] = f'{type(e).__name__}: {e}'
        rows.append(r)
        if len(rows) % 200 == 0: print(len(rows), file=sys.stderr)

df = pd.DataFrame(rows)
df.to_pickle(WORK / 'features.pkl')
df[['class', 'filename', 'source_path', 'size_bytes', 'mtime_ns', 'sha256']].to_csv(WORK / 'original_snapshot.csv', index=False)
print(df.groupby('class').size().to_dict(), 'readable', int(df.readable.sum()), 'unique sha', df.sha256.nunique())
