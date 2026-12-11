# DepthMapPipeline (`depthwall`)

`depthwall` is a command-line tool that turns a piece of 2D art into a **parallax wallpaper kit** for [Wallpaper Engine](https://www.wallpaperengine.io/): a depth map, cut-out layers and preview animations, with the art fitted to your screen (3440×1440 ultrawide by default, any size with `--size`).

Wallpaper Engine can generate a depth map on its own, but on anime-style art the result often tears outlines away from characters and blurs fine detail like hair. `depthwall` runs a stronger depth model, cleans up its output for line art, and splits the image into layers that can move independently.

Everything runs on [ONNX Runtime](https://onnxruntime.ai/), on an NVIDIA GPU (CUDA), any DirectX 12 GPU (DirectML), or the CPU. No PyTorch needed.

## What you get

For each input image, `depthwall` writes a folder containing:

| Output | What it's for |
|---|---|
| `canvas.png` | The art fitted to the target size (cropped, or with the sides extended) |
| `depth.png` | Depth map, **white = near**. Feed this to Wallpaper Engine's *Depth Parallax* effect |
| `depth_inverted.png` | Same, black = near, in case it reads backwards |
| `depth_16bit.png` | 16-bit version for hand-editing without banding |
| `layers/layer_0_background.png` | Background with the character removed and the hole filled |
| `layers/layer_1_front.png` | Character cut-out (transparent PNG) |
| `preview_depth.gif`, `preview_layers.gif` | Rough motion previews, so you can judge the result before opening Wallpaper Engine |
| `sheet.jpg` | Contact sheet: canvas, depth, layers |
| `info.json` | Settings used, plus a sanity score (`layer_rest_psnr_db`; above ~40 means the layers stack back into the original cleanly) |

## How it works

1. **Fit the canvas.** `auto` mode crops when that loses 25% of the image or less, and otherwise *extends* the sides. Extension is filled from the background only, so the character is never smeared or mirrored into the margins. Art that would be enlarged more than 1.5× is first run through a bundled **4× anime upscaler** (Real-ESRGAN anime 6B).
2. **Estimate depth.** [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Large on GPU, Small on CPU) runs twice: once at the model's native scale for overall layout, and once at higher resolution for sharp edges and thin parts (hair, weapon tips). The detail pass's fine detail is fused onto the base pass, and each pass is averaged with a mirrored copy to reduce noise.
3. **Clean up for line art.** Depth models tend to give anime outlines the background's depth, which makes the outlines tear away from the character when the parallax moves. Dark lines next to near regions are pulled to the character's depth, then the depth map is smoothed so its edges snap to color edges.
4. **Split into layers.** The depth map is split into layers (character and background by default) with a multi-level Otsu threshold. The background is filled in behind the character, so when the layers slide apart you see background instead of a hole.
5. **Preview.** Motion previews and a contact sheet are rendered so you can check the result quickly.

The depth result and the upscale are cached per image, so re-running with different canvas, cleanup or layer settings takes seconds.

---

## Setup

Requires Python **3.11–3.14** (64-bit). From the repo folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[cuda,dev]"
```

Pick **one** runtime extra:

| Extra | Runs on | Notes |
|---|---|---|
| `[cuda]` | NVIDIA GPUs | Installs `onnxruntime-gpu[cuda,cudnn]`, which brings the CUDA and cuDNN runtime libraries along as pip packages (a few GB), so you **don't** need the CUDA Toolkit. Current builds target CUDA 13, so update your NVIDIA driver if it's old. |
| `[directml]` | Any DirectX 12 GPU on Windows | Somewhat slower than CUDA, but no driver or CUDA version issues. |
| `[cpu]` | CPU only | Defaults to the Small model; about 40–60 s per image. |

Only have one of `onnxruntime`, `onnxruntime-gpu` or `onnxruntime-directml` installed at a time; they conflict. To check that the GPU is visible:

```powershell
python -c "import onnxruntime as o; print(o.get_available_providers())"
```

You want `CUDAExecutionProvider` (or `DmlExecutionProvider`) in that list.

The first run downloads the depth model into `models/` from the [Depth-Anything-ONNX releases](https://github.com/fabio-sim/Depth-Anything-ONNX/releases) (Large ≈ 1.3 GB, Small ≈ 100 MB).

## Usage

```powershell
depthwall art.png                      # -> output\art\
depthwall inputs\ -o output            # a whole folder
depthwall art.png --size 2560x1440     # a different screen size
```

Common tweaks:

```powershell
depthwall art.png --fit cover --focus 0.5,0.3      # fill the screen, keep the upper-middle
depthwall art.png --fit blur                       # letterbox on a blurred copy instead of extending
depthwall art.png --layers 3                       # background / mid / front
depthwall art.png --thresholds 0.4                 # move the character/background cut (0..1, higher = less in front)
depthwall art.png --detail-max-mp 1.2              # sharper detail pass, needs much more VRAM (see below)
depthwall art.png --outline 5 --smooth 8           # thicker line art, softer depth
depthwall art.png --upscale off
```

**Hand-fixing a depth map:** paint over `depth.png` in any image editor (white = near), then run:

```powershell
depthwall art.png --depth-from output\art\depth.png
```

This rebuilds the layers and previews from your edited map. `depthwall --help` lists every option.

### GPU memory and speed

The depth model is a vision transformer, so its memory use grows with the **square** of the number of image patches it processes. A large detail pass can overflow the GPU's VRAM. On Windows the NVIDIA driver doesn't fail when that happens: it quietly spills into system RAM ("Shared GPU memory" in Task Manager), and a run that should take seconds can take many minutes.

- `depthwall` caps ONNX Runtime at **VRAM minus 3 GB** by default, so an overflow becomes an error it catches. It then retries the detail pass at a smaller size. Lower the cap with `--gpu-mem-gb 10` if other apps need VRAM (Wallpaper Engine itself uses some).
- The default detail pass for Large is 1.0 megapixel. If you raise it with `--detail-max-mp`, raise it a little at a time.
- For a hard guarantee, open NVIDIA Control Panel → *Manage 3D settings* → **CUDA - Sysmem Fallback Policy** and set it to **Prefer No Sysmem Fallback**, either globally or for your venv's `python.exe`. Then an overflow is always an error, never a slowdown.

A healthy GPU run takes seconds per step, not minutes. On an RTX 5070 Ti, a full run with the Large model takes about 10 seconds.

## Using the kit in Wallpaper Engine

There are two ways to use the output. Try the first one first.

**A. Depth Parallax (one image + depth map)**, per the [Wallpaper Engine depth parallax docs](https://docs.wallpaperengine.io/en/scene/parallax/depthparallax.html):

1. Create a scene wallpaper from `canvas.png`.
2. In **Scene options**, set **Camera Parallax** to **Enabled**. On the image layer, set **Parallax Depth** to `0` for X and Y.
3. Add the **Depth Parallax** effect to the layer. When it asks for a **Depth Map**, import `depth.png` instead of pressing *Generate*.
4. If things move the wrong way, use `depth_inverted.png` (or the generator's **Invert** option).
5. Start with low **Depth** values and raise them. **Occlusion Performance** quality is the docs' recommended default.

**B. Layer parallax (cut-out layers)**, per the [Wallpaper Engine parallax intro](https://docs.wallpaperengine.io/en/scene/parallax/introduction.html):

1. Create the scene from `layer_0_background.png`, then add `layer_1_front.png` as a second image layer on top.
2. Enable **Camera Parallax**. Give each layer its own **parallax depth**: small for the background, larger for the front.
3. Scale the background layer up slightly (around 105%). Otherwise the edges can show Wallpaper Engine's grey backdrop when it shifts.

You can also combine the two: layers for the big separation, plus Depth Parallax on the front layer for depth within the character.

The preview GIFs only approximate these effects; they are not Wallpaper Engine's actual shader.

### Falling petals and leaves from the art itself

If the art has small things floating in the background (petals, leaves, embers), `--sprites` cuts them out as transparent PNGs to use as particle textures. It also paints them out of the canvas, so static copies don't sit frozen while particle copies fall past them:

```powershell
depthwall art.png --sprites
depthwall art.png --sprites --sprites-skip 2     # leave sprite 2 where it is
```

You get `sprites/sprite_0.png` (largest first) and so on, plus `sprites/overview.jpg` showing what was found and the number of each. Only blobs in the background count (not on the character), and text is ignored. Re-import the new `canvas.png` and `depth.png` afterwards, since the petals are now gone from both.

In Wallpaper Engine ([particle docs](https://docs.wallpaperengine.io/en/scene/particles/tutorial/getting_started.html)):

1. **Add Asset**. Pick a falling-leaves particle preset and edit it, or add a blank **Particle System**.
2. Select the layer, click **Edit**, and in **Material** use **Browse** next to **Albedo**, or drag `sprite_0.png` into the particle editor.
3. If the preset tints its particles, set its color initializer to white so your sprites keep their colors.
4. For a few drifting petals rather than a storm, keep the count and rate low. Rotation and turbulence make them flutter instead of slide.

### Starting new wallpapers from a template (optional)

`tools/new_we_project.py` copies a Wallpaper Engine project you've set up once as a template, gives the copy a new title, and drops `canvas.png`, `depth.png` and any sprites into an `_import` folder inside it.

To use it, first build one wallpaper by hand the way you like it (for example: the image layer with Depth Parallax and Parallax Depth 0/0, plus a "Petals" particle layer), and save it in Wallpaper Engine's `projects\myprojects` folder as `_depthwall_template`. Then:

```powershell
depthwall art.png --sprites
python tools\new_we_project.py "My Wallpaper" --from output\art
```

If Wallpaper Engine isn't installed in the default Steam folder, pass `--we-dir` with the path to your `myprojects` folder. Open the new project and swap in the files from `_import`: main image → `canvas.png`, Depth Parallax → Depth Map → `depth.png`, and the particle layer's Albedo → `sprite_0.png`. The swap happens in the editor because Wallpaper Engine converts images into its own format on import.

## Tests

```powershell
pytest
```

The tests use small synthetic images and don't need the depth model.

## Licenses

- **This project's code:** MIT, see [`LICENSE`](LICENSE).
- **Depth Anything V2:** the **Small** model is Apache-2.0. **Base and Large are CC-BY-NC-4.0 (non-commercial only).** That's fine for personal wallpapers and free Workshop uploads; don't use Base or Large for paid work.
- **ONNX exports of Depth Anything:** [fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX), Apache-2.0 (see `licenses/`).
- **Upscaler:** Real-ESRGAN `x4plus_anime_6B` by Xintao Wang, BSD-3-Clause (see `licenses/`), converted to ONNX with `tools/export_realesrgan_onnx.py`.
- **Your art** belongs to its artists. Only use art you have the right to use. `inputs/` and `output/` are git-ignored so images aren't committed by accident.
