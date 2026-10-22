"""Depth estimation and clean-up.

Pipeline:
  1. Base pass at the model's native scale (good global layout).
  2. Optional detail pass at higher resolution (sharper edges, thin parts),
     whose high frequencies are fused onto the base pass.
  3. Horizontal-flip test-time augmentation on each pass (less noise).
  4. Robust normalisation to 0..1 (1 = nearest).
  5. Outline compensation: grow near regions a few px over dark lineart, so a
     character's outline moves with the character instead of the background.
  6. Edge-aware smoothing (guided filter) so depth edges snap to colour edges.
"""

from __future__ import annotations

import cv2
import numpy as np

from .model import DepthModel, infer_size


def _pass(model: DepthModel, rgb: np.ndarray, size, tta: bool) -> np.ndarray:
    d = model.infer(rgb, size)
    if tta:
        d = 0.5 * (d + model.infer(rgb[:, ::-1].copy(), size)[:, ::-1])
    return d


def estimate(
    model: DepthModel,
    rgb: np.ndarray,
    base_short: int = 518,
    detail_short: int = 1036,
    detail_max_pixels: int = 1_400_000,
    tta: bool = True,
    log=print,
) -> np.ndarray:
    """Relative inverse depth (larger = nearer), float32, same size as rgb."""
    h, w = rgb.shape[:2]
    size = infer_size(w, h, base_short, max_pixels=10**9)
    log(f"  base pass at {size[0]}x{size[1]}")
    base = _pass(model, rgb, size, tta)
    if not detail_short or detail_short <= base_short:
        return base

    det = None
    while det is None:
        dsize = infer_size(w, h, detail_short, detail_max_pixels)
        if dsize[0] <= size[0] * 1.2:
            return base
        log(f"  detail pass at {dsize[0]}x{dsize[1]}")
        try:
            det = _pass(model, rgb, dsize, tta)
        except Exception as e:  # GPU out of memory: retry smaller, then give up on detail
            msg = str(e).lower()
            if not any(s in msg for s in ("alloc", "memory", "oom")):
                raise
            detail_max_pixels = int(detail_max_pixels * 0.6)
            log(f"  out of memory, retrying detail pass smaller (--detail-max-mp {detail_max_pixels / 1e6:.2f})")

    # Align detail pass to base pass (scale + shift least squares), then keep the
    # base pass's low frequencies and the detail pass's high frequencies.
    A = np.stack([det.ravel(), np.ones(det.size, np.float32)], 1)
    coef, *_ = np.linalg.lstsq(A[::7], base.ravel()[::7], rcond=None)
    det = det * coef[0] + coef[1]
    sigma = max(2.0, min(h, w) / 48.0)
    low = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)
    return low(base) + (det - low(det))


def normalize(d: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(d, [lo_pct, hi_pct])
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """He et al. guided filter, grayscale guide. Both float32 0..1."""
    k = (2 * radius + 1, 2 * radius + 1)
    box = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = box(guide), box(src)
    cov = box(guide * src) - mI * mp
    var = box(guide * guide) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return (box(a) * guide + box(b)).astype(np.float32)


def outline_compensate(d: np.ndarray, rgb: np.ndarray, radius: int) -> np.ndarray:
    """Grow nearer regions over dark, thin lineart only.

    A plain grey dilation would fatten every near region. Instead we dilate and
    keep the dilated value only on pixels that look like lineart (darker than
    their surroundings), which is where the network tends to put background
    depth on a character's outline.
    """
    if radius <= 0:
        return d
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    grown = cv2.dilate(d, k)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    local = cv2.GaussianBlur(gray, (0, 0), radius * 1.5 + 1)
    line = np.clip((local - gray - 0.04) / 0.10, 0, 1)  # darker than surroundings
    line = cv2.dilate(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return d + (grown - d) * line


def refine(
    d: np.ndarray,
    rgb: np.ndarray,
    outline_px: int = 3,
    guided_radius: int = 6,
    guided_eps: float = 1e-3,
    blur_px: float = 0.0,
    gamma: float = 1.0,
) -> np.ndarray:
    d = normalize(d)
    d = outline_compensate(d, rgb, outline_px)
    if guided_radius > 0:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        d = guided_filter(gray, d, guided_radius, guided_eps)
    if blur_px > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur_px)
    d = normalize(d, 0.1, 99.9)
    if gamma != 1.0:
        d = d ** (1.0 / gamma)
    return d
