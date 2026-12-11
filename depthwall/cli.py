"""depthwall: turn an image into a Wallpaper Engine-ready parallax kit.

    python -m depthwall art.png                 # one image
    python -m depthwall inputs/ -o output/      # a whole folder
    python -m depthwall art.png --depth-from output/art/depth.png   # re-run with a hand-edited depth map
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import __version__
from . import canvas as cv
from . import depth as dp
from . import layers as ly
from . import preview as pv

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="depthwall", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="image files or folders")
    p.add_argument("-o", "--out", type=Path, default=Path("output"), help="output folder (default: ./output)")
    p.add_argument("--version", action="version", version=f"depthwall {__version__}")

    g = p.add_argument_group("canvas")
    g.add_argument("--size", default="3440x1440", help="wallpaper size WxH (default 3440x1440)")
    g.add_argument("--fit", default="auto", choices=["auto", "cover", "extend", "blur"], help="how to fit other aspect ratios (default auto)")
    g.add_argument("--focus", default="0.5,0.4", help="cover mode: which part stays, x,y in 0..1 (default 0.5,0.4 = slightly above centre)")
    g.add_argument("--max-crop", type=float, default=0.25, help="auto mode: max fraction cropped before switching to extend (default 0.25)")
    g.add_argument("--upscale", default="auto", choices=["auto", "off"], help="auto: 4x anime upscaler (Real-ESRGAN) when the art must be enlarged more than --upscale-above")
    g.add_argument("--upscale-above", type=float, default=1.5, help="enlargement factor that triggers the upscaler (default 1.5)")
    g.add_argument("--upscale-cmd", help='use an external upscaler instead, e.g. "realesrgan-ncnn-vulkan -i {in} -o {out}"')

    g = p.add_argument_group("depth")
    g.add_argument("--model", default="auto", choices=["auto", "small", "base", "large"], help="auto = large on GPU, small on CPU")
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"])
    g.add_argument("--model-dir", type=Path, help="where model files are cached (default: ./models)")
    g.add_argument("--base", type=int, default=518, help="base pass short side (default 518, the model's native scale)")
    g.add_argument("--detail", type=int, default=1036, help="detail pass short side, 0 to disable (default 1036)")
    g.add_argument("--detail-max-mp", type=float, help="detail pass pixel cap in megapixels (default 1.0 for large, 1.4 for small/base). Memory grows with the square of this")
    g.add_argument("--gpu-mem-gb", type=float, help="cap on ONNX Runtime's GPU memory (default: VRAM minus 3 GB). Stops spilling into slow shared memory")
    g.add_argument("--no-tta", action="store_true", help="skip the flipped second pass (2x faster, slightly noisier)")
    g.add_argument("--outline", type=int, default=3, help="outline compensation in px (default 3; 0 = off)")
    g.add_argument("--smooth", type=int, default=6, help="edge-aware smoothing radius in px (default 6; 0 = off)")
    g.add_argument("--blur", type=float, default=0.0, help="extra Gaussian blur on the final depth map in px")
    g.add_argument("--gamma", type=float, default=1.0, help=">1 pushes more of the image toward 'near'")
    g.add_argument("--depth-from", type=Path, help="use this depth map (white = near) instead of running the model")

    g = p.add_argument_group("layers & previews")
    g.add_argument("--layers", type=int, default=2, help="number of parallax layers (default 2 = character + background; 0 = skip)")
    g.add_argument("--thresholds", help="manual layer cut points in 0..1, e.g. 0.35,0.7")
    g.add_argument("--margin", type=int, help="how far (px) hidden areas are filled behind nearer layers (default 3%% of width)")
    g.add_argument("--no-preview", action="store_true", help="skip preview GIFs")
    g.add_argument("--sprites", action="store_true", help="cut small floating things (petals, leaves, embers) out of the background as particle textures, and paint them out of the canvas")
    g.add_argument("--sprites-skip", help="sprite numbers to leave alone, from sprites/overview.jpg, e.g. 1,3")
    return p.parse_args(argv)

# Collect input files
# If a folder is given, all images inside it are added. If a file is given, it is added. If a file/folder does not exist, exit with an error.
def collect(inputs):
    files = []
    for i in inputs:
        if i.is_dir():
            files += sorted(f for f in i.iterdir() if f.suffix.lower() in IMAGE_EXT)
        elif i.exists():
            files.append(i)
        else:
            sys.exit(f"not found: {i}")
    return files

# Load an image and convert it to RGB, discarding any alpha channel. If the image has an alpha channel, it is composited over a black background.
def load_rgb(path: Path) -> np.ndarray:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im)
    return np.array(im.convert("RGB"))

# Run an external upscaler command on the given RGB image. The command should contain {in} and {out} placeholders for the input and output file paths. The input image is saved as a temporary PNG file, the command is run, and the output image is loaded and returned as a NumPy array.
def external_upscale(cmd: str, rgb: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in.png", Path(td) / "out.png"
        Image.fromarray(rgb).save(src)
        parts = [a.strip('"') for a in shlex.split(cmd, posix=(sys.platform != "win32"))]
        args = [a.replace("{in}", str(src)).replace("{out}", str(dst)) for a in parts]
        subprocess.run(args, check=True)
        return load_rgb(dst)


def save_png(a, path):
    Image.fromarray(a).save(path, optimize=False, compress_level=4)


def process(path: Path, args, model_holder: dict):
    t0 = time.time()
    tw, th = (int(v) for v in args.size.lower().split("x"))
    focus = tuple(float(v) for v in args.focus.split(","))
    out = args.out / path.stem
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n== {path.name}")

    rgb = load_rgb(path)
    h, w = rgb.shape[:2]
    plan = cv.make_plan(w, h, tw, th, args.fit, focus, args.max_crop)
    print(f"  source {w}x{h} -> {plan.mode}, scale {plan.scale:.2f}x")
    if args.upscale != "off" and plan.scale > args.upscale_above:
        if args.upscale_cmd:
            print("  running external upscaler")
            rgb = external_upscale(args.upscale_cmd, rgb)
        else:
            ucache = out / "upscaled_cache.png"
            ukey = out / "upscaled_cache.key"
            key = f"{path.resolve()}|{path.stat().st_mtime_ns}|{rgb.shape}"
            if ucache.exists() and ukey.exists() and ukey.read_text() == key:
                print("  reusing cached upscale")
                rgb = load_rgb(ucache)
            else:
                from .upscale import Upscaler

                # created per image and freed right after, so its GPU memory is
                # released before the depth model needs it
                up = Upscaler(args.device, args.gpu_mem_gb)
                print(f"  upscaling 4x with Real-ESRGAN anime ({up.device})")
                rgb = up(rgb)
                del up
                save_png(rgb, ucache)
                ukey.write_text(key)
        h, w = rgb.shape[:2]
        plan = cv.make_plan(w, h, tw, th, plan.mode, focus, args.max_crop)
        print(f"  upscaled to {w}x{h}, now scale {plan.scale:.2f}x")
    elif plan.scale > 2.0:
        print(f"  note: enlarging {plan.scale:.1f}x without upscaler will look soft")

    if args.depth_from:
        canvas = cv.apply(plan, rgb, "image")
        d = np.array(Image.open(args.depth_from)).astype(np.float32)
        if d.ndim == 3:
            d = d[..., :3].mean(axis=2)
        d = cv2.resize(d, (tw, th), interpolation=cv2.INTER_CUBIC)
        depth = dp.normalize(d, 0, 100)
        print(f"  using depth map {args.depth_from}")
    else:
        if "model" not in model_holder:
            from .model import DepthModel
            import onnxruntime as ort

            device = args.device
            name = args.model
            if name == "auto":
                avail = ort.get_available_providers()
                gpu = device in ("cuda", "dml") or (device == "auto" and any(p in avail for p in ("CUDAExecutionProvider", "DmlExecutionProvider")))
                name = "large" if gpu else "small"
            model_holder["model"] = DepthModel(name, device, args.model_dir, args.gpu_mem_gb)
            m = model_holder["model"]
            print(f"  model: {m.name} on {m.active}")
        model = model_holder["model"]
        detail_mp = args.detail_max_mp or (1.0 if model.name == "large" else 1.4)
        # cache the network output so re-runs that only change canvas/refine/layer
        # options are fast
        key = f"{model.name}|{args.base}|{args.detail}|{detail_mp}|{not args.no_tta}|{rgb.shape}|{path.stat().st_mtime_ns}|{args.upscale_cmd}"
        cache = out / "raw_depth_cache.npz"
        raw = None
        if cache.exists():
            try:
                z = np.load(cache)
                if str(z["key"]) == key:
                    raw = z["depth"]
                    print("  reusing cached depth (delete raw_depth_cache.npz to force)")
            except Exception:
                raw = None
        if raw is None:
            raw = dp.estimate(model, rgb, args.base, args.detail, int(detail_mp * 1e6), not args.no_tta)
            np.savez_compressed(cache, depth=raw.astype(np.float32), key=key)
        bg = None
        if plan.mode == "extend":
            # background = the far cluster of the depth map; used so the side
            # extension is filled from background only, never the character
            rn = dp.normalize(raw)
            t = ly.multi_otsu(rn[::4, ::4].ravel(), 2)[0]
            bg = cv2.erode((rn < t - 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        canvas = cv.apply(plan, rgb, "image", bg)
        raw_canvas = cv.apply(plan, raw, "depth", bg)
        depth = dp.refine(raw_canvas, canvas, args.outline, args.smooth, blur_px=args.blur, gamma=args.gamma)

    sprite_info = None
    if args.sprites:
        from . import sprites as sp

        if args.thresholds:
            cut = float(args.thresholds.split(",")[0])
        else:
            cut = ly.multi_otsu(depth[::4, ::4].ravel(), 3)[0]
        front = ly.clean_mask(depth > cut, close_px=max(3, int(tw * 0.012)))
        found = sp.detect(canvas, front)
        skip = {int(v) for v in args.sprites_skip.split(",")} if args.sprites_skip else set()
        use = [s for s in found if s.idx not in skip]
        sdir = out / "sprites"
        sdir.mkdir(exist_ok=True)
        for old in sdir.glob("*"):
            old.unlink()
        Image.fromarray(sp.overview(canvas, found)).save(sdir / "overview.jpg", quality=88)
        for s in use:
            Image.fromarray(sp.cutout(canvas, s)).save(sdir / f"sprite_{s.idx}.png")
        if use:
            canvas, depth = sp.remove(canvas, depth, sp.removal_mask(depth.shape, use))
        sprite_info = {"found": len(found), "used": [s.idx for s in use], "removed_from_canvas": bool(use)}
        print(f"  sprites: found {len(found)}, cut out and removed {len(use)} (see sprites/overview.jpg)")

    save_png(canvas, out / "canvas.png")
    d8 = np.clip(depth * 255 + 0.5, 0, 255).astype(np.uint8)
    save_png(d8, out / "depth.png")
    save_png(255 - d8, out / "depth_inverted.png")
    Image.fromarray(np.clip(depth * 65535 + 0.5, 0, 65535).astype(np.uint16)).save(out / "depth_16bit.png")

    info = {
        "source": str(path),
        "version": __version__,
        "canvas": [tw, th],
        "fit": plan.mode,
        "scale": round(plan.scale, 3),
        "depth": "white = near",
        "model": getattr(model_holder.get("model"), "name", None) if not args.depth_from else f"from {args.depth_from}",
    }
    if sprite_info:
        info["sprites"] = sprite_info

    layers = []
    if args.layers and args.layers > 1:
        thr = [float(v) for v in args.thresholds.split(",")] if args.thresholds else None
        layers, thr = ly.split(canvas, depth, args.layers, thr, args.margin)
        ldir = out / "layers"
        ldir.mkdir(exist_ok=True)
        for old in ldir.glob("layer_*.png"):
            old.unlink()
        names = []
        for i, L in enumerate(layers):
            tag = "background" if i == 0 else ("front" if i == len(layers) - 1 else f"mid{i}")
            name = f"layer_{i}_{tag}.png"
            save_png(L, ldir / name)
            names.append(name)
        # rest-pose reconstruction check: layers stacked should look like the canvas
        rec = ly.composite(layers)
        mse = float(np.mean((rec.astype(np.float32) - canvas.astype(np.float32)) ** 2))
        psnr = 10 * np.log10(255**2 / max(mse, 1e-9))
        info["layers"] = names
        info["thresholds"] = [round(t, 3) for t in thr]
        info["layer_rest_psnr_db"] = round(psnr, 1)
        print(f"  {len(layers)} layers at depth cuts {', '.join(f'{t:.2f}' for t in thr)} (stack vs original: {psnr:.1f} dB)")

    if not args.no_preview:
        pv.save_gif(pv.depth_frames(canvas, depth), out / "preview_depth.gif")
        if layers:
            pv.save_gif(pv.layer_frames(layers), out / "preview_layers.gif")
    pv.sheet(canvas, depth, layers or [np.dstack([canvas, np.full(canvas.shape[:2], 255, np.uint8)])], out / "sheet.jpg")

    info["seconds"] = round(time.time() - t0, 1)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"  done in {info['seconds']}s -> {out}")


def main(argv=None):
    args = parse_args(argv)
    files = collect(args.inputs)
    if not files:
        sys.exit("no images found")
    if args.depth_from and len(files) > 1:
        sys.exit("--depth-from works with one image at a time")
    holder = {}
    for f in files:
        process(f, args, holder)


if __name__ == "__main__":
    main()
