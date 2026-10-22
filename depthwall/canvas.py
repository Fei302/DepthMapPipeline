"""Fit artwork of any aspect ratio onto the wallpaper canvas (default 3440x1440).

Modes
  cover   scale to fill, crop the overflow (use --focus to pick what stays)
  extend  scale to fit, fill the sides by mirroring the edges and blurring them
          progressively (seamless on flat or simple backgrounds)
  blur    scale to fit, fill the sides with a blurred, dimmed, enlarged copy
  auto    cover if that crops <= --max-crop of the image, otherwise extend

The same plan is applied to the image and to its depth map so they stay aligned.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Plan:
    mode: str
    tw: int
    th: int
    scale: float
    ox: int  # x of the scaled art's left edge inside the canvas (negative = cropped)
    oy: int
    sw: int  # scaled art size
    sh: int

    @property
    def art_box(self):
        """Visible art rectangle in canvas coords (x0, y0, x1, y1)."""
        return (max(0, self.ox), max(0, self.oy), min(self.tw, self.ox + self.sw), min(self.th, self.oy + self.sh))


def make_plan(w, h, tw, th, mode="auto", focus=(0.5, 0.4), max_crop=0.25) -> Plan:
    cover_s = max(tw / w, th / h)
    fit_s = min(tw / w, th / h)
    if mode == "auto":
        crop = 1.0 - (tw * th) / (w * h * cover_s * cover_s)
        mode = "cover" if crop <= max_crop else "extend"
    s = cover_s if mode == "cover" else fit_s
    sw, sh = int(round(w * s)), int(round(h * s))
    if mode == "cover":
        ox = int(round((tw - sw) * focus[0]))
        oy = int(round((th - sh) * focus[1]))
    else:
        ox, oy = (tw - sw) // 2, (th - sh) // 2
    return Plan(mode, tw, th, s, ox, oy, sw, sh)


def _resize(a, w, h):
    interp = cv2.INTER_LANCZOS4 if w > a.shape[1] else cv2.INTER_AREA
    out = cv2.resize(a, (w, h), interpolation=interp)
    return np.clip(out, 0, 255) if a.dtype == np.uint8 else out


def _paste(canvas, art, ox, oy):
    th, tw = canvas.shape[:2]
    sh, sw = art.shape[:2]
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(tw, ox + sw), min(th, oy + sh)
    canvas[y0:y1, x0:x1] = art[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
    return canvas


def apply(plan: Plan, a: np.ndarray, kind: str = "image", bg: np.ndarray | None = None) -> np.ndarray:
    """Apply a plan to an image (uint8 HxWx3) or depth map (float HxW, kind='depth').

    bg: optional source-resolution mask (1 = background). In extend mode the sides
    are filled only from background pixels, so the character is never smeared or
    mirrored into the extension.
    """
    from .layers import push_pull_fill

    art = _resize(a, plan.sw, plan.sh)
    if plan.mode == "cover":
        return _paste(np.zeros((plan.th, plan.tw) + a.shape[2:], a.dtype), art, plan.ox, plan.oy)

    x0, y0, x1, y1 = plan.art_box
    inside = np.zeros((plan.th, plan.tw), np.uint8)
    inside[y0:y1, x0:x1] = 1
    ramp = max(plan.tw, plan.th) * 0.12
    art_f = art.astype(np.float32)
    art3 = art_f if art_f.ndim == 3 else art_f[..., None]

    if plan.mode == "extend":
        src = np.ones(art.shape[:2], np.float32) if bg is None else cv2.resize(bg.astype(np.float32), (plan.sw, plan.sh), interpolation=cv2.INTER_AREA)
        known = _paste(np.zeros((plan.th, plan.tw), np.float32), (src > 0.5).astype(np.float32), plan.ox, plan.oy)
        if known.sum() < 100:  # no background found: fall back to all edge pixels
            known = inside.astype(np.float32)
        placed = _paste(np.zeros((plan.th, plan.tw, art3.shape[2]), np.float32), art3, plan.ox, plan.oy)
        out = push_pull_fill(placed, known)
        out = cv2.GaussianBlur(out, (0, 0), ramp * 0.05)
        if out.ndim == 2:
            out = out[..., None]
        fade = max(plan.tw, plan.th) * 0.012
    else:  # blur
        if kind == "depth":
            out = np.full((plan.th, plan.tw, 1), float(np.percentile(a, 3)), np.float32)
        else:
            cs = max(plan.tw / a.shape[1], plan.th / a.shape[0])
            big = _resize(a, int(round(a.shape[1] * cs)), int(round(a.shape[0] * cs))).astype(np.float32)
            b = _paste(np.zeros((plan.th, plan.tw, 3), np.float32), big, (plan.tw - big.shape[1]) // 2, (plan.th - big.shape[0]) // 2)
            out = cv2.GaussianBlur(b, (0, 0), ramp * 0.3) * 0.8
        fade = ramp * 0.04

    # blend the art over the backdrop with a soft inner edge
    art_layer = _paste(out.copy(), art3, plan.ox, plan.oy)
    inner = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    w_art = np.clip(inner / fade, 0, 1)[..., None]
    out = art_layer * w_art + out * (1 - w_art)
    if a.ndim == 2:
        out = out[..., 0]
    if a.dtype == np.uint8:
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return out.astype(a.dtype)
