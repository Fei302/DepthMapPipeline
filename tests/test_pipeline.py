"""Tests that run without downloading the depth model (synthetic images)."""

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from depthwall import canvas as cv
from depthwall import depth as dp
from depthwall import layers as ly
from depthwall.cli import main

BG = (140, 40, 70)
FG = (240, 220, 60)


def synthetic(w=600, h=800):
    """A yellow 'character' disc on a flat maroon background, plus its depth."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = BG
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, FG, -1)
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (20, 20, 20), 3)  # lineart
    depth = np.full((h, w), 0.1, np.float32)
    cv2.circle(depth, (w // 2, h // 2), min(w, h) // 4 - 3, 0.9, -1)  # outline left at bg depth
    return img, depth


def test_multi_otsu_separates_clusters():
    # Random data stands in for an image's depth values. Each seed gives a different random
    # dataset, so this checks 25 different ones, and the same 25 on every run (no flaky failures).
    for seed in range(25):
        rng = np.random.default_rng(seed)
        lo = rng.normal(0.2, 0.03, 5000).clip(0, 1)
        hi = rng.normal(0.8, 0.03, 5000).clip(0, 1)
        mid = rng.normal(0.5, 0.02, 5000).clip(0, 1)
        # Any cut inside the empty gap splits the groups equally well, so check the split, not an exact value.
        (t,) = ly.multi_otsu(np.concatenate([lo, hi]), 2)
        assert lo.max() < t <= hi.min(), f"seed {seed}"
        t3 = ly.multi_otsu(np.concatenate([lo, mid, hi]), 3)
        assert len(t3) == 2, f"seed {seed}"
        assert lo.max() < t3[0] <= mid.min() and mid.max() < t3[1] <= hi.min(), f"seed {seed}"


def test_plan_modes():
    assert cv.make_plan(2000, 1094, 3440, 1440).mode == "cover"  # ~23% crop
    assert cv.make_plan(900, 1200, 3440, 1440).mode == "extend"  # portrait
    p = cv.make_plan(900, 1200, 3440, 1440, "blur")
    assert p.sh == 1440 and p.sw == 1080


@pytest.mark.parametrize("mode", ["cover", "extend", "blur"])
def test_apply_shapes(mode):
    img, depth = synthetic()
    plan = cv.make_plan(600, 800, 1720, 720, mode)
    out = cv.apply(plan, img, "image", (depth < 0.5).astype(np.float32))
    d = cv.apply(plan, depth, "depth", (depth < 0.5).astype(np.float32))
    assert out.shape == (720, 1720, 3) and out.dtype == np.uint8
    assert d.shape == (720, 1720) and d.dtype == np.float32


def test_extend_fills_from_background_only():
    img, depth = synthetic()
    plan = cv.make_plan(600, 800, 1720, 720, "extend")
    out = cv.apply(plan, img, "image", (depth < 0.5).astype(np.float32))
    side = out[:, :200].reshape(-1, 3).astype(float)
    assert np.abs(side.mean(0) - np.array(BG)).max() < 6  # no yellow smeared in


def test_outline_compensation_moves_lineart_to_foreground():
    img, depth = synthetic()
    before = depth.copy()
    after = dp.outline_compensate(before, img, radius=4)
    h, w = depth.shape
    r = min(w, h) // 4
    # a pixel on the black outline ring should now read as near
    assert before[h // 2, w // 2 + r] < 0.5 < after[h // 2, w // 2 + r]
    # flat background far from the disc is untouched
    assert after[5, 5] == pytest.approx(before[5, 5])


def test_split_reconstructs_at_rest():
    img, depth = synthetic()
    layers, thr = ly.split(img, depth, 2, margin=40)
    assert len(layers) == 2 and layers[0][..., 3].min() == 255
    rec = ly.composite(layers)
    mse = np.mean((rec.astype(float) - img.astype(float)) ** 2)
    assert 10 * np.log10(255**2 / max(mse, 1e-9)) > 30
    # the background layer behind the disc is filled with background colour
    h, w = depth.shape
    assert np.abs(layers[0][h // 2, w // 2, :3].astype(float) - np.array(BG)).max() < 10


def test_push_pull_fill():
    img = np.zeros((64, 64, 3), np.float32)
    img[:] = (10, 20, 30)
    known = np.ones((64, 64), np.float32)
    known[20:40, 20:40] = 0
    img[20:40, 20:40] = 255
    out = ly.push_pull_fill(img, known)
    assert np.allclose(out[30, 30], (10, 20, 30), atol=1)


def test_cli_with_depth_map(tmp_path):
    img, depth = synthetic()
    src = tmp_path / "art.png"
    dmap = tmp_path / "art_depth.png"
    Image.fromarray(img).save(src)
    Image.fromarray((depth * 255).astype(np.uint8)).save(dmap)
    out = tmp_path / "out"
    main([str(src), "--depth-from", str(dmap), "-o", str(out), "--size", "860x360", "--upscale", "off"])
    res = out / "art"
    for f in ["canvas.png", "depth.png", "depth_inverted.png", "depth_16bit.png", "sheet.jpg",
              "preview_depth.gif", "preview_layers.gif", "info.json",
              "layers/layer_0_background.png", "layers/layer_1_front.png"]:
        assert (res / f).exists(), f
    assert Image.open(res / "canvas.png").size == (860, 360)
    info = json.loads((res / "info.json").read_text())
    assert info["depth"] == "white = near"


def test_sprites_found_cut_and_removed(tmp_path):
    img, depth = synthetic(1200, 600)
    petal = (220, 30, 30)
    cv2.ellipse(img, (120, 100), (22, 14), 30, 0, 360, petal, -1)  # in the background
    cv2.ellipse(img, (1050, 480), (18, 12), -20, 0, 360, petal, -1)
    cv2.putText(img, "ABC", (900, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (230, 40, 40), 4)  # text: must be ignored
    src, dmap = tmp_path / "a.png", tmp_path / "a_d.png"
    Image.fromarray(img).save(src)
    Image.fromarray((depth * 255).astype(np.uint8)).save(dmap)
    out = tmp_path / "out"
    main([str(src), "--depth-from", str(dmap), "-o", str(out), "--size", "1200x600", "--upscale", "off", "--no-preview", "--sprites"])
    info = json.loads((out / "a" / "info.json").read_text())
    assert info["sprites"]["found"] == 2
    spr = np.array(Image.open(out / "a" / "sprites" / "sprite_0.png"))
    assert spr.shape[2] == 4 and spr[..., 3].max() == 255 and spr[0, 0, 3] == 0
    canvas = np.array(Image.open(out / "a" / "canvas.png"))
    assert np.abs(canvas[100, 120].astype(float) - np.array(BG)).max() < 25  # petal painted out


def test_upscaler_runs():
    from depthwall.upscale import Upscaler

    up = Upscaler("cpu")
    up.tile = 48  # force tiling on a tiny image
    img = np.random.randint(0, 255, (70, 100, 3), np.uint8)
    out = up(img, log=lambda *a, **k: None)
    assert out.shape == (280, 400, 3)
