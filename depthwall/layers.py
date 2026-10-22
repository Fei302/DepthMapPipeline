"""Split an image into parallax layers by depth, with occluded areas filled.

Each layer is a full-canvas RGBA image. Layer 0 is the opaque background;
higher layers are nearer. Where a nearer layer covers a farther one, the farther
layer is extended underneath it (within `margin` px) by filling, so that when the
layers slide apart in Wallpaper Engine you see plausible background instead of
a hole or a ghost copy of the foreground.
"""

from __future__ import annotations

import cv2
import numpy as np


def multi_otsu(values: np.ndarray, classes: int, bins: int = 256) -> list[float]:
    """Thresholds splitting values (0..1) into `classes` groups (Otsu, via DP)."""
    hist, edges = np.histogram(values, bins=bins, range=(0, 1))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    W = np.concatenate([[0], np.cumsum(p)])
    S = np.concatenate([[0], np.cumsum(p * centers)])

    neg = -1e18

    def score(i, j):  # bins [i, j); empty classes are not allowed
        w = W[j] - W[i]
        return neg if w <= 1e-6 else (S[j] - S[i]) ** 2 / w

    best = np.full((classes + 1, bins + 1), neg)
    arg = np.zeros((classes + 1, bins + 1), int)
    best[0, 0] = 0.0
    for k in range(1, classes + 1):
        for j in range(k, bins + 1):
            for i in range(k - 1, j):
                if best[k - 1, i] == neg:
                    continue
                sc = score(i, j)
                if sc == neg:
                    continue
                v = best[k - 1, i] + sc
                if v > best[k, j]:
                    best[k, j], arg[k, j] = v, i
    if best[classes, bins] == neg:  # not enough distinct values for that many classes
        return multi_otsu(values, classes - 1, bins) if classes > 2 else [0.5]
    cuts, j = [], bins
    for k in range(classes, 0, -1):
        j = arg[k, j]
        cuts.append(j)
    cuts = sorted(cuts)[1:]  # drop the 0
    return [float(edges[c]) for c in cuts]


def push_pull_fill(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill unknown pixels smoothly from known ones (pyramid push-pull)."""
    a = img.astype(np.float32) * known[..., None]
    m = known.astype(np.float32)
    pyr = [(a, m)]
    while min(m.shape) > 2 and m.min() < 0.999:
        a, m = cv2.pyrDown(a), cv2.pyrDown(m)
        if a.ndim == 2:
            a = a[..., None]
        pyr.append((a, m))
    a, m = pyr[-1]
    color = a / np.maximum(m[..., None], 1e-6)
    for a, m in reversed(pyr[:-1]):
        up = cv2.pyrUp(color, dstsize=(m.shape[1], m.shape[0]))
        if up.ndim == 2:
            up = up[..., None]
        mm = np.clip(m, 0, 1)[..., None]
        color = a + (1 - mm) * up
    return color


def clean_mask(mask: np.ndarray, close_px: int = 30, min_frac: float = 0.0005) -> np.ndarray:
    """Tidy a near/far split: close small gaps, fill enclosed holes, drop specks.

    Background regions that are small and touch the foreground (an earring that
    hangs at mid depth, a gap between strands of hair) are merged into the
    foreground; isolated small foreground specks are dropped.
    """
    m = mask.astype(np.uint8)
    h, w = m.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    # only accept closing where it adds small pockets, not big swaths of background
    added = (closed > 0) & (m == 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(added.astype(np.uint8), 8)
    limit = h * w * 0.004
    keep_add = np.zeros(n, bool)
    keep_add[1:] = stats[1:, cv2.CC_STAT_AREA] < limit
    m = (m > 0) | keep_add[lab]
    # fill background holes fully enclosed by foreground (not touching the border)
    inv = (~m).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    x, y, bw, bh, area = (stats[:, i] for i in range(5))
    touches = (x == 0) | (y == 0) | (x + bw == w) | (y + bh == h)
    fill = ~touches & (area < h * w * 0.02)
    fill[0] = False
    m |= fill[lab]
    # drop tiny foreground specks
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < h * w * min_frac
    m &= ~small[lab]
    return m


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def split(
    rgb: np.ndarray,
    depth: np.ndarray,
    n_layers: int = 3,
    thresholds: list[float] | None = None,
    margin: int | None = None,
    softness: float = 0.03,
    feather_px: float = 1.0,
    close_frac: float = 0.012,
):
    """Return (layers, thresholds). layers: list of HxWx4 uint8, far to near."""
    h, w = depth.shape
    if margin is None:
        margin = int(round(w * 0.03))
    if thresholds is None:
        sample = depth[::4, ::4].ravel()
        if n_layers == 2:
            # "character vs deep background": the lower cut of a 3-way split keeps
            # mid-depth parts of the character (collars, earrings, hair behind the
            # head) with the character instead of leaving them in the background
            thresholds = multi_otsu(sample, 3)[:1]
        else:
            thresholds = multi_otsu(sample, n_layers)
    thresholds = sorted(thresholds)
    n = len(thresholds) + 1

    # cum[k] = how much a pixel belongs to layer k or anything nearer.
    # Masks are cleaned so a character doesn't leave pieces of itself (an earring,
    # a strand of hair at slightly lower depth) behind in the farther layer.
    cum = [np.ones_like(depth)]
    prev = None
    for t in thresholds:
        m = clean_mask(depth > t, close_px=max(3, int(w * close_frac)))
        if prev is not None:
            m &= prev  # nearer layers nest inside farther ones
        prev = m
        soft = _smoothstep((depth - t) / (2 * softness) + 0.5)
        # inside the cleaned mask: fully in; outside: only the soft depth edge
        cum.append(np.maximum(m.astype(np.float32), soft * cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))).astype(np.float32))
    cum.append(np.zeros_like(depth))

    img = rgb.astype(np.float32)
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    layers = []
    for k in range(n):
        band = np.clip(cum[k] - cum[k + 1], 0, 1)
        nearer = cum[k + 1]
        band_hard = (band > 0.5).astype(np.uint8)
        if k == 0:
            ext = np.ones_like(depth)  # background is opaque everywhere
        else:
            ext = cv2.dilate(band_hard, ring).astype(np.float32) * nearer
            ext = cv2.GaussianBlur(ext, (0, 0), max(1.0, margin * 0.15))
        alpha = np.clip(band + ext, 0, 1)
        if feather_px > 0 and k > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), feather_px)

        if k < n - 1 and nearer.max() > 0.01:
            # fill from this band's own pixels, eroded so the nearer layer's edge
            # (outline, antialiasing, in-between depths) neither bleeds into the
            # fill nor survives as fragments in this layer
            mine = (1 - cum[1]) if k == 0 else band
            src = cv2.erode((mine > 0.5).astype(np.uint8), erode, iterations=2).astype(np.float32)
            filled = push_pull_fill(img, src) if src.sum() > 0 else img
            keep = cv2.GaussianBlur(src, (0, 0), 1.5)[..., None]
            color = img * keep + filled * (1 - keep)
        else:
            color = img
        rgba = np.dstack([np.clip(color + 0.5, 0, 255), alpha * 255 + 0.5]).astype(np.uint8)
        layers.append(rgba)
    return layers, thresholds


def composite(layers: list[np.ndarray], shifts: list[tuple[float, float]] | None = None) -> np.ndarray:
    """Alpha-composite layers far->near, optionally shifting each by (dx, dy) px."""
    h, w = layers[0].shape[:2]
    out = np.zeros((h, w, 3), np.float32)
    for i, L in enumerate(layers):
        if shifts:
            dx, dy = shifts[i]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            L = cv2.warpAffine(L, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = L[..., 3:4].astype(np.float32) / 255
        out = out * (1 - a) + L[..., :3].astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
