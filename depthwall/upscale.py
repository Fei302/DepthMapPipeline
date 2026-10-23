"""Built-in 4x anime upscaler: Real-ESRGAN x4plus_anime_6B (BSD-3, Xintao Wang),
exported to ONNX by tools/export_realesrgan_onnx.py. Runs tiled so big images fit
in memory."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .model import create_session

WEIGHTS = Path(__file__).resolve().parent / "weights" / "realesrgan_x4plus_anime_6b.onnx"
SCALE = 4


class Upscaler:
    def __init__(self, device: str = "auto", gpu_mem_gb: float | None = None):
        self.session, self.device = create_session(WEIGHTS, device, gpu_mem_gb)
        self.tile = 192 if self.device == "cpu" else 512
        self.pad = 12

    def __call__(self, rgb: np.ndarray, log=print) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
        out = np.zeros((3, h * SCALE, w * SCALE), np.float32)
        t, p = self.tile, self.pad
        ys, xs = list(range(0, h, t)), list(range(0, w, t))
        n, i = len(ys) * len(xs), 0
        for y0 in ys:
            for x0 in xs:
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                # read a padded tile, keep only its centre so seams don't show
                py0, px0 = max(0, y0 - p), max(0, x0 - p)
                py1, px1 = min(h, y1 + p), min(w, x1 + p)
                tile = x[:, py0:py1, px0:px1][None]
                o = self.session.run(None, {"image": np.ascontiguousarray(tile)})[0][0]
                oy, ox = (y0 - py0) * SCALE, (x0 - px0) * SCALE
                out[:, y0 * SCALE : y1 * SCALE, x0 * SCALE : x1 * SCALE] = o[:, oy : oy + (y1 - y0) * SCALE, ox : ox + (x1 - x0) * SCALE]
                i += 1
                if n > 4 and (i % max(1, n // 10) == 0 or i == n):
                    log(f"\r  upscaling {i}/{n} tiles", end="")
        if n > 4:
            log("")
        return np.clip(out.transpose(1, 2, 0) * 255 + 0.5, 0, 255).astype(np.uint8)
