import numpy as np
def bilateral_segments(thumb):
    """Count bright vertical limb segments in a 128x128 grayscale thumbnail.
    Returns (n_segments, gap_depth). Heuristic, validated visually on contact sheets."""
    t = thumb.astype(np.float32)
    prof = t[int(128*.15):int(128*.85)].mean(0)
    prof = np.convolve(prof, np.ones(5)/5, mode='same')
    lo, hi = np.percentile(prof, 3), np.percentile(prof, 97)
    if hi - lo < 5: return 1, 1.0
    p = (prof - lo) / (hi - lo)
    on = p > 0.45
    segs = []; i = 0
    while i < 128:
        if on[i]:
            j = i
            while j < 128 and on[j]: j += 1
            segs.append([i, j]); i = j
        else: i += 1
    merged = []
    for s in segs:  # merge across tiny gaps (<4 px of 128)
        if merged and s[0] - merged[-1][1] < 4: merged[-1][1] = s[1]
        else: merged.append(s)
    big = [s for s in merged if s[1] - s[0] >= 12]
    if len(big) < 2: return len(big), 1.0
    big = sorted(big, key=lambda s: s[1]-s[0], reverse=True)[:2]; big.sort()
    gap = p[big[0][1]:big[1][0]]
    depth = float(gap.min()) if len(gap) else 1.0
    w0, w1 = big[0][1]-big[0][0], big[1][1]-big[1][0]
    n = 2 if depth < 0.3 and min(w0, w1) / max(w0, w1) > 0.4 else 1
    return n, depth
