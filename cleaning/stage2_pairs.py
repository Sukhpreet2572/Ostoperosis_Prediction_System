"""Stage 2: re-derive the 3,388 pHash candidate pairs and measure each unique
non-identical content pair with geometric registration + pixel comparison.
Output: Cleaned_Dataset/_work/pairs_all.pkl, pair_metrics.pkl
"""
from pathlib import Path
import numpy as np, pandas as pd, cv2

BASE = Path(__file__).resolve().parents[1]
WORK = BASE / 'cleaning' / '_work'
df = pd.read_pickle(WORK / 'features.pkl')

h = np.array([int(x, 2) for x in df.phash], dtype=np.uint64)
lut = np.array([bin(i).count('1') for i in range(256)], np.uint8)
pairs = []
for i in range(len(h) - 1):
    d = lut[(h[i + 1:] ^ h[i]).view(np.uint8).reshape(-1, 8)].sum(1)
    for o in np.flatnonzero(d <= 5):
        pairs.append((i, i + 1 + int(o), int(d[o])))
P = pd.DataFrame(pairs, columns=['i', 'j', 'phash_distance'])
P['sha_a'] = df.sha256.values[P.i]; P['sha_b'] = df.sha256.values[P.j]
P.to_pickle(WORK / 'pairs_all.pkl')
assert len(P) == 3388, len(P)

rep = df.groupby('sha256').first()  # representative file per content
cache = {}
MAXS = 900


def load(sha):
    if sha not in cache:
        g = cv2.imdecode(np.fromfile(rep.loc[sha, 'source_path'], np.uint8), cv2.IMREAD_GRAYSCALE)
        cache[sha] = g
    return cache[sha]


def small(g):
    s = MAXS / max(g.shape)
    return (cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA), s) if s < 1 else (g, 1.0)


orb = cv2.ORB_create(3000)
clahe = cv2.createCLAHE(2.0, (8, 8))


def register(a, b):
    """Similarity transform mapping a -> b (both small). Returns dict."""
    ka, da = orb.detectAndCompute(clahe.apply(a), None)
    kb, db = orb.detectAndCompute(clahe.apply(b), None)
    res = {'inliers': 0, 'matches': 0}
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return res, None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < .8 * x[1].distance]
    res['matches'] = len(good)
    if len(good) < 8:
        return res, None
    pa = np.float32([ka[x.queryIdx].pt for x in good]); pb = np.float32([kb[x.trainIdx].pt for x in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000, confidence=.999)
    if M is None:
        return res, None
    res['inliers'] = int(inl.sum())
    return res, M


def compare(a, b, M):
    """Warp a onto b with M; coverage fractions + NCC/MAD in overlap."""
    ha, wa = a.shape; hb, wb = b.shape
    wa_img = cv2.warpAffine(a.astype(np.float32), M, (wb, hb), flags=cv2.INTER_LINEAR, borderValue=-1)
    mask = cv2.warpAffine(np.ones_like(a, np.uint8), M, (wb, hb), flags=cv2.INTER_NEAREST) > 0
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    cov_b = mask.mean()  # fraction of b covered by a
    # fraction of a that lands inside b: map b's mask back
    Mi = cv2.invertAffineTransform(M)
    mask_a = cv2.warpAffine(np.ones_like(b, np.uint8), Mi, (wa, ha), flags=cv2.INTER_NEAREST) > 0
    cov_a = mask_a.mean()
    if mask.sum() < 500:
        return dict(cov_a=cov_a, cov_b=cov_b, ncc=np.nan, mad=np.nan)
    x = wa_img[mask]; y = b.astype(np.float32)[mask]
    ncc = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan
    return dict(cov_a=float(cov_a), cov_b=float(cov_b), ncc=ncc, mad=float(np.abs(x - y).mean()),
                mean_shift=float(y.mean() - x.mean()), p99_diff=float(np.percentile(np.abs(x - y), 99)))


def grad(x):
    x = cv2.GaussianBlur(x.astype(np.float32), (3, 3), 0)
    return cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))


def nccf(x, y):
    x = x.ravel(); y = y.ravel()
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan


def stretch_metrics(A, B):
    """Resize both (possibly anisotropically) onto the smaller common grid.
    A true resized/stretched copy gives near-1 intensity AND gradient NCC."""
    w = min(A.shape[1], B.shape[1], 512); hh = min(A.shape[0], B.shape[0], 512)
    a = cv2.resize(A, (w, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(B, (w, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    # intensity-normalised MAD (robust to brightness/contrast change)
    an = (a - a.mean()) / (a.std() + 1e-6); bn = (b - b.mean()) / (b.std() + 1e-6)
    return {'stretch_ncc': nccf(a, b), 'stretch_grad_ncc': nccf(grad(a), grad(b)),
            'stretch_mad': float(np.abs(a - b).mean()), 'stretch_norm_mad': float(np.abs(an - bn).mean()),
            'aspect_a': A.shape[1] / A.shape[0], 'aspect_b': B.shape[1] / B.shape[0]}


def affine_metrics(a, b, sa_, sb_):
    """Full 6-dof affine (allows anisotropic scaling + crop). Grad-NCC in overlap."""
    ka, da = orb.detectAndCompute(clahe.apply(a), None); kb, db = orb.detectAndCompute(clahe.apply(b), None)
    res = {'aff_inliers': 0}
    if da is None or db is None or len(ka) < 10 or len(kb) < 10: return res
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < .8 * x[1].distance]
    if len(good) < 8: return res
    pa = np.float32([ka[x.queryIdx].pt for x in good]); pb = np.float32([kb[x.trainIdx].pt for x in good])
    M, inl = cv2.estimateAffine2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=5000, confidence=.999)
    if M is None: return res
    sx = float(np.hypot(M[0, 0], M[1, 0])); sy = float(np.hypot(M[0, 1], M[1, 1]))
    res.update(aff_inliers=int(inl.sum()), aff_sx=sx * sa_ / sb_, aff_sy=sy * sa_ / sb_,
               aff_shear=float(abs(M[0, 0] * M[0, 1] + M[1, 0] * M[1, 1]) / (sx * sy + 1e-9)))
    if sx < .05 or sy < .05 or sx > 20 or sy > 20: return res
    hb, wb = b.shape
    wa_img = cv2.warpAffine(a.astype(np.float32), M, (wb, hb), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ones_like(a, np.uint8), M, (wb, hb), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
    mask_a = cv2.warpAffine(np.ones_like(b, np.uint8), cv2.invertAffineTransform(M), (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST) > 0
    res.update(aff_cov_b=float(mask.mean()), aff_cov_a=float(mask_a.mean()))
    if mask.sum() > 500:
        res.update(aff_ncc=nccf(wa_img[mask], b.astype(np.float32)[mask]),
                   aff_grad_ncc=nccf(grad(wa_img)[mask], grad(b)[mask]))
    return res


def ecc_metrics(A, B):
    """Put both images on a common 192x384-ish grid (aspect of B), then refine a
    full affine with ECC from several inits (identity and mirrored). After
    alignment report gradient NCC in the overlap: same radiograph -> high,
    different knee with similar layout -> markedly lower."""
    hb, wb = B.shape
    s = 384 / max(hb, wb); W_, H_ = max(32, round(wb * s)), max(32, round(hb * s))
    b = cv2.GaussianBlur(cv2.resize(B, (W_, H_), interpolation=cv2.INTER_AREA).astype(np.float32), (3, 3), 0)
    best = {'ecc_cc': np.nan, 'ecc_grad_ncc': np.nan, 'ecc_cov': np.nan, 'ecc_flip': False}
    for flip in (False, True):
        a0 = cv2.flip(A, 1) if flip else A
        a = cv2.GaussianBlur(cv2.resize(a0, (W_, H_), interpolation=cv2.INTER_AREA).astype(np.float32), (3, 3), 0)
        for zoom in (1.0, 1.15, 0.87):
            M0 = np.array([[zoom, 0, (1 - zoom) * W_ / 2], [0, zoom, (1 - zoom) * H_ / 2]], np.float32)
            try:
                cc, M = cv2.findTransformECC(b, a, M0.copy(), cv2.MOTION_AFFINE,
                                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
            except cv2.error:
                continue
            # M maps b coords -> a coords; warp a into b frame
            wa_img = cv2.warpAffine(a, M, (W_, H_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            mask = cv2.warpAffine(np.ones_like(a, np.uint8), M, (W_, H_), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            mask = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
            if mask.mean() < .3:
                continue
            g = nccf(grad(wa_img)[mask], grad(b)[mask])
            if np.isnan(best['ecc_grad_ncc']) or g > best['ecc_grad_ncc']:
                best = {'ecc_cc': float(cc), 'ecc_grad_ncc': g, 'ecc_cov': float(mask.mean()), 'ecc_flip': flip}
    return best


U = P[P.sha_a != P.sha_b].copy()
U['key'] = [tuple(sorted(t)) for t in zip(U.sha_a, U.sha_b)]
U = U.groupby('key').agg(phash_distance=('phash_distance', 'min'), n_file_pairs=('i', 'size')).reset_index()
out = []
for n, (key, dist, nfp) in enumerate(U[['key', 'phash_distance', 'n_file_pairs']].itertuples(index=False)):
    sa, sb = key
    A, B = load(sa), load(sb)
    r = {'sha_a': sa, 'sha_b': sb, 'phash_distance': dist, 'n_file_pairs': nfp,
         'wa': A.shape[1], 'ha': A.shape[0], 'wb': B.shape[1], 'hb': B.shape[0]}
    a, sa_ = small(A); b, sb_ = small(B)
    # whole-image thumbnail NCC (ignores geometry)
    ta = cv2.resize(A, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    tb = cv2.resize(B, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    r['thumb_ncc'] = float(np.corrcoef(ta.ravel(), tb.ravel())[0, 1])
    if A.shape == B.shape:
        d = np.abs(A.astype(np.int16) - B.astype(np.int16))
        r['same_dims_mad'] = float(d.mean()); r['same_dims_maxdiff'] = int(d.max())
        r['same_dims_frac_changed'] = float((d > 10).mean())
    best = None
    for flip in (False, True):
        a2 = cv2.flip(a, 1) if flip else a
        reg, M = register(a2, b)
        if M is None:
            cand = dict(reg, flip=flip)
        else:
            c = compare(a2, b, M)
            s = float(np.hypot(M[0, 0], M[1, 0])); ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
            # scale in original-pixel units: b_orig = s * a_orig * (sa_/sb_)
            cand = dict(reg, flip=flip, scale_small=s, scale_orig=s * sa_ / sb_, angle=ang, tx=float(M[0, 2] / sb_), ty=float(M[1, 2] / sb_), **c)
        score = (cand.get('ncc', -1) if cand['inliers'] >= 15 and not np.isnan(cand.get('ncc', np.nan)) else -2) + cand['inliers'] / 1e4
        if best is None or score > best[0]:
            best = (score, cand)
        if not flip and cand['inliers'] >= 40 and cand.get('ncc', 0) > .9:
            break
    r.update(best[1])
    r.update(stretch_metrics(A, B))
    r.update(affine_metrics(a, b, sa_, sb_))
    r.update(ecc_metrics(A, B))
    out.append(r)
    if n % 50 == 0: print(n, flush=True)
pd.DataFrame(out).to_pickle(WORK / 'pair_metrics.pkl')
print('done', len(out))
