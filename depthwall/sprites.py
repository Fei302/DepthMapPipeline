"""Find small floating elements painted into the background (petals, leaves,
embers, sparkles), cut them out as transparent sprites for a Wallpaper Engine
particle system, and paint them out of the canvas so the static copies don't
sit still while the particle copies fall.

Detection: small, compact, saturated blobs that stand out from the local
background colour and lie in the background (not on the character).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Sprite:
    idx: int
    box: tuple[int, int, int, int]  # x, y, w, h in canvas px
    area: int
    hue: float  # OpenCV hue 0..180
    mask: np.ndarray  # bool, box-sized


def _local_background(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.medianBlur(small, 15), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def _hue_dist(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def detect(
    rgb: np.ndarray,
    front: np.ndarray,
    min_sat: int = 110,
    min_contrast: float = 40.0,
    min_area_frac: float = 2e-5,
    max_area_frac: float = 1.5e-3,
    min_fill: float = 0.35,
    min_solidity: float = 0.75,
    hue_tol: float = 15.0,
) -> list[Sprite]:
    """front: bool mask of the character (anything on it is ignored)."""
    h, w = front.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    blab = cv2.cvtColor(_local_background(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    contrast = np.linalg.norm(lab - blab, axis=2)
    cand = ((hsv[..., 1] > min_sat) & (contrast > min_contrast)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    near_front = cv2.dilate(front.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if not (h * w * min_area_frac < area < h * w * max_area_frac):
            continue
        if area / (bw * bh) < min_fill or max(bw, bh) > 5 * max(1, min(bw, bh)):
            continue
        m = labels[y : y + bh, x : x + bw] == i
        # petals/leaves are solid convex-ish shapes; text glyphs and line
        # fragments are not
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
        filled = np.zeros(m.shape, np.uint8)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        holes = (int(filled.sum()) - int(m.sum())) / max(area, 1)  # letters like A, B, O have holes
        if hull <= 0 or area / hull < min_solidity or holes > 0.02:
            continue
        if near_front[y : y + bh, x : x + bw][m].mean() > 0.2:
            continue
        hue = float(np.median(hsv[y : y + bh, x : x + bw, 0][m]))
        found.append(Sprite(0, (x, y, bw, bh), area, hue, m))
    if not found:
        return []

    # keep the dominant colour family (the petals), drop one-off coloured specks
    hues = [s.hue for s in found]
    best = max(hues, key=lambda c: sum(_hue_dist(c, o) <= hue_tol for o in hues))
    keep = [s for s in found if _hue_dist(s.hue, best) <= hue_tol]
    keep.sort(key=lambda s: -s.area)
    for i, s in enumerate(keep):
        s.idx = i
    return keep


def cutout(rgb: np.ndarray, s: Sprite, pad: int = 6, min_size: int = 128) -> np.ndarray:
    """Transparent RGBA sprite. Alpha comes from contrast against the local
    background, so soft brush edges stay soft and the pale background is not
    carried along as a halo. Small sprites are enlarged (smoothly) so the
    texture holds up at particle size."""
    x, y, bw, bh = s.box
    H, W = rgb.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + bw + pad), min(H, y + bh + pad)
    crop = rgb[y0:y1, x0:x1].astype(np.float32)
    bg = _local_background(rgb)[y0:y1, x0:x1].astype(np.float32)

    core = np.zeros(crop.shape[:2], np.uint8)
    core[y - y0 : y - y0 + bh, x - x0 : x - x0 + bw] = s.mask
    region = cv2.dilate(core, np.ones((5, 5), np.uint8)) > 0
    fg = crop[core > 0].mean(0)
    # project each pixel onto the bg->fg line to estimate coverage
    v = fg - bg
    a = ((crop - bg) * v).sum(2) / np.maximum((v * v).sum(2), 1e-3)
    a = np.clip(a, 0, 1) * region
    a = np.maximum(a, cv2.erode(core, np.ones((3, 3), np.uint8)).astype(np.float32))
    # un-mix the background from edge pixels; pixels with ~no coverage take the
    # sprite's own colour so the softened edge below never picks up background
    unmixed = np.clip(bg + (crop - bg) / np.maximum(a[..., None], 0.05), 0, 255)
    color = np.where(a[..., None] > 0.15, unmixed, fg)
    a = cv2.GaussianBlur(a, (0, 0), 0.7)
    rgba = np.dstack([np.clip(color, 0, 255), a * 255]).astype(np.uint8)
    side = max(rgba.shape[:2])
    if side < min_size:
        f = min_size / side
        rgba = cv2.resize(rgba, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    # square canvas, centred, so rotation in WE doesn't clip
    side = max(rgba.shape[:2])
    sq = np.zeros((side, side, 4), np.uint8)
    oy, ox = (side - rgba.shape[0]) // 2, (side - rgba.shape[1]) // 2
    sq[oy : oy + rgba.shape[0], ox : ox + rgba.shape[1]] = rgba
    return sq


def removal_mask(shape, sprites: list[Sprite], grow: int = 5) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for s in sprites:
        x, y, bw, bh = s.box
        m[y : y + bh, x : x + bw] |= s.mask.astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))


def remove(rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray):
    """Paint the sprites out of the image and the depth map."""
    if not mask.any():
        return rgb, depth
    img = cv2.inpaint(rgb, mask, 9, cv2.INPAINT_TELEA)
    # soften the patch slightly so it matches a painterly/blurred background
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0)[..., None]
    img = (img * (1 - soft) + blur * soft).astype(np.uint8)
    d = cv2.inpaint((depth * 65535).astype(np.uint16), mask, 9, cv2.INPAINT_TELEA).astype(np.float32) / 65535
    return img, d


def overview(rgb: np.ndarray, sprites: list[Sprite], width: int = 1720) -> np.ndarray:
    out = rgb.copy()
    for s in sprites:
        x, y, bw, bh = s.box
        cv2.rectangle(out, (x - 6, y - 6), (x + bw + 6, y + bh + 6), (40, 255, 120), 4)
        cv2.putText(out, str(s.idx), (x + bw + 10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(out, str(s.idx), (x + bw + 10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 255, 120), 3, cv2.LINE_AA)
    f = width / out.shape[1]
    return cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
