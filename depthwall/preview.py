"""Previews: an animated parallax GIF and a contact sheet, so results can be
judged without opening Wallpaper Engine. The depth preview is an approximation
of a depth-displacement effect, not Wallpaper Engine's exact shader."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from .layers import composite


def _orbit(frames, amp):
    for i in range(frames):
        t = 2 * math.pi * i / frames
        yield amp * math.cos(t), amp * 0.5 * math.sin(t)


def depth_frames(rgb, depth, width=960, frames=36, strength=0.025, focus=0.5):
    s = width / rgb.shape[1]
    img = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    d = cv2.resize(depth, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = d.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    amp = strength * w
    rel = d - focus  # nearer than focus moves with the mouse, farther moves against
    out = []
    for dx, dy in _orbit(frames, amp):
        # iterate twice so the displacement is sampled at roughly the right spot
        mx, my = gx - dx * rel, gy - dy * rel
        dd = cv2.remap(d, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - focus
        mx, my = gx - dx * dd, gy - dy * dd
        out.append(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out


def layer_frames(layers, width=960, frames=36, strength=0.025):
    s = width / layers[0].shape[1]
    small = [cv2.resize(L, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for L in layers]
    n = len(small)
    amp = strength * small[0].shape[1]
    weights = [(-0.5 + i / max(n - 1, 1)) for i in range(n)]  # far moves against, near with
    return [composite(small, [(dx * wt, dy * wt) for wt in weights]) for dx, dy in _orbit(frames, amp)]


def save_gif(frames, path, fps=24):
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)


def sheet(rgb, depth, layers, path, width=1600):
    """Canvas | depth on top, layers (on a checkerboard) below."""
    half = width // 2
    s = half / rgb.shape[1]
    sz = (half, int(round(rgb.shape[0] * s)))
    top = np.hstack([
        cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA),
        cv2.cvtColor(cv2.resize((depth * 255).astype(np.uint8), sz, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB),
    ])
    lw = width // len(layers)
    lsz = (lw, int(round(rgb.shape[0] * lw / rgb.shape[1])))
    yy, xx = np.mgrid[0 : lsz[1], 0 : lsz[0]]
    checker = np.where(((yy // 12) + (xx // 12)) % 2 == 0, 200, 140).astype(np.float32)[..., None].repeat(3, 2)
    tiles = []
    for L in layers:
        t = cv2.resize(L, lsz, interpolation=cv2.INTER_AREA).astype(np.float32)
        a = t[..., 3:4] / 255
        tiles.append((t[..., :3] * a + checker * (1 - a)).astype(np.uint8))
    bottom = np.hstack(tiles)
    bottom = cv2.copyMakeBorder(bottom, 8, 0, 0, width - bottom.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
    img = np.vstack([top, bottom])
    Image.fromarray(img).save(path, quality=88)
