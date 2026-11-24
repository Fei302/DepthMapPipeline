# DepthMapPipeline (`depthwall`)

This repository will be used for creating wallpapers for my 3440x1440 desktop. Mainly for my convenience.

`depthwall` turns a piece of art into a **Wallpaper Engine parallax kit** sized for a 3440×1440 ultrawide:

| Output | What it's for |
|---|---|
| `canvas.png` | The art fitted to 3440×1440 (cropped, or with the sides extended) |
| `depth.png` | Depth map, **white = near**. Feed this to WE's *Depth Parallax* effect |
| `depth_inverted.png` | Same, black = near, in case WE reads it backwards |
| `depth_16bit.png` | 16-bit version for hand-editing without banding |
| `layers/layer_0_background.png` | Background with the character removed and the hole filled |
| `layers/layer_1_front.png` | Character cut-out (transparent PNG) |
| `preview_depth.gif`, `preview_layers.gif` | Rough motion previews, so you can judge before opening WE |
| `sheet.jpg` | Contact sheet: canvas, depth, layers |
| `info.json` | Settings used, plus a sanity score (`layer_rest_psnr_db`, above ~40 means the layers stack back into the original cleanly) |

What it does beyond WE's built-in generator:

- **Depth Anything V2** (Large on GPU), run twice: once at native scale for overall layout, once at higher resolution for sharp edges and thin parts (hair, weapon tips). The two are fused, and each pass is averaged with a mirrored copy to cut noise.
- **Outline compensation.** Anime lineart tends to get assigned the background's depth, which makes outlines tear away from the character. Dark lines next to near regions get pulled to the character's depth.
- **Edge-aware smoothing.** Depth edges snap to colour edges.
- **Ultrawide fitting.** `auto` crops when that loses ≤25% of the image, otherwise it *extends* the sides. Extension is filled from the background only, so the character never gets smeared or mirrored into the margins.
- **4× anime upscaling** (Real-ESRGAN anime 6B, bundled) when art would otherwise be stretched more than 1.5×.
- **Layer split with fill-behind.** The background layer is inpainted behind the character, so when layers slide apart you see background instead of a hole.

Everything runs on ONNX Runtime. No PyTorch needed.

---

## Setup (desktop, RTX 5070 Ti)

Needs Python **3.11–3.14** (64-bit). From the repo folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[cuda,dev]"
```

`[cuda]` installs `onnxruntime-gpu[cuda,cudnn]`. That pulls the CUDA and cuDNN runtime DLLs in as pip packages (a few GB), so you **don't** need to install the CUDA Toolkit. Current `onnxruntime-gpu` builds target CUDA 13, so your NVIDIA driver needs to be recent. If you haven't updated it in a while, update it first.

Check that the GPU is visible:

```powershell
python -c "import onnxruntime as o; print(o.get_available_providers())"
```

You want `CUDAExecutionProvider` in that list.

**If CUDA won't cooperate,** DirectML works on any DX12 GPU and has no driver or CUDA version dance. It's somewhat slower but still far faster than CPU:

```powershell
pip uninstall -y onnxruntime-gpu
pip install -e ".[directml]"
```

Only have one of `onnxruntime`, `onnxruntime-gpu` or `onnxruntime-directml` installed at a time. They clash.

**Laptop / CPU only:** `pip install -e ".[cpu,dev]"`. It defaults to the Small model on CPU, which takes about 40–60 s per image.

The first run downloads the depth model into `models/` from the [Depth-Anything-ONNX releases](https://github.com/fabio-sim/Depth-Anything-ONNX/releases) (Large ≈ 1.3 GB, Small ≈ 100 MB).

## Usage

```powershell
depthwall art.png                      # -> output\art\
depthwall inputs\ -o output            # whole folder
```

Common tweaks:

```powershell
depthwall art.png --fit cover --focus 0.5,0.3      # fill the screen, keep the upper-middle
depthwall art.png --fit blur                       # letterbox on a blurred copy instead of extending
depthwall art.png --layers 3                       # background / mid / front
depthwall art.png --thresholds 0.4                 # move the character/background cut (0..1, higher = less in front)
depthwall art.png --detail-max-mp 1.2              # sharper detail pass, needs much more VRAM (see below)
depthwall art.png --outline 5 --smooth 8           # thicker lineart, softer depth
depthwall art.png --upscale off
```

Re-runs are fast: the depth network result and the upscale are cached per image. Only the fitting, clean-up and layer steps rerun.

**Hand-fixing a depth map:** paint over `depth.png` in any editor (white = near), then run:

```powershell
depthwall art.png --depth-from output\art\depth.png
```

This rebuilds the layers and previews from your edited map.

`depthwall --help` lists everything.

### If it's slow or your PC bogs down

The depth model is a vision transformer, so its memory use grows with the **square** of the image's pixel count. A large detail pass can overflow the GPU's VRAM. On Windows the NVIDIA driver doesn't fail when that happens: it quietly spills into system RAM ("Shared GPU memory" in Task Manager), and everything slows to a crawl. You'll see dedicated GPU memory pinned at full and shared memory climbing.

- `depthwall` caps ONNX Runtime at **VRAM minus 3 GB** by default, so an overflow becomes an error it catches. It then retries the detail pass smaller. Lower the cap with `--gpu-mem-gb 10` if other apps need VRAM (Wallpaper Engine itself uses some).
- The default detail pass for Large is 1.0 MP. If you raise it with `--detail-max-mp`, raise it a little at a time.
- For a hard guarantee, open NVIDIA Control Panel → *Manage 3D settings* → **CUDA - Sysmem Fallback Policy** and set it to **Prefer No Sysmem Fallback**. You can apply it to everything, or only to `python.exe` from your venv. With that set, an overflow is always an error and never a slowdown.

A healthy run on the GPU takes seconds per step, not minutes.

The occasional `Memcpy nodes are added to the graph` warning from older versions was harmless: a few small operations ran on the CPU. It's now silenced.

## Into Wallpaper Engine

Two ways to use the kit. Try the first one first.

**A. Depth Parallax (one image + depth map)**, per the [WE depth parallax docs](https://docs.wallpaperengine.io/en/scene/parallax/depthparallax.html):

1. Create a scene wallpaper from `canvas.png`.
2. In **Scene options**, set **Camera Parallax** to **Enabled**. On the image layer, set **Parallax Depth** to `0` for X and Y.
3. Add the **Depth Parallax** effect to the layer. When it asks for a **Depth Map**, import `depth.png` instead of pressing *Generate*.
4. If things move the wrong way, use `depth_inverted.png` (or the generator's **Invert** option).
5. Start with low **Depth** values and raise them. **Occlusion Performance** quality is the docs' recommended default.

**B. Layer parallax (cut-out layers)**, per the [WE parallax intro](https://docs.wallpaperengine.io/en/scene/parallax/introduction.html):

1. Create the scene from `layer_0_background.png`, then add `layer_1_front.png` as a second image layer on top.
2. Enable **Camera Parallax**. Give each layer its own **parallax depth**: small for the background, larger for the front.
3. Scale the background layer up slightly (around 105%). Otherwise the edges can show WE's grey backdrop when it shifts, which the docs warn about.

You can also combine the two: layers for the big separation, plus Depth Parallax on the front layer for depth within the character.

### Falling petals / leaves from the art itself

If the art has small things floating in the background (petals, leaves, embers), `--sprites` cuts them out as transparent PNGs. It also paints them out of the canvas, so the static copies don't sit frozen while particle copies fall past them:

```powershell
depthwall art.png --sprites
depthwall art.png --sprites --sprites-skip 2     # leave sprite 2 where it is
```

You get `sprites/sprite_0.png` (largest first) and so on, plus `sprites/overview.jpg` showing what was found and the number of each. Only blobs in the background count (not on the character), and text is ignored. The depth result is cached, so re-running with `--sprites` takes seconds. Then re-import the new `canvas.png` and `depth.png`, since the petals are now gone from both.

In Wallpaper Engine ([particle docs](https://docs.wallpaperengine.io/en/scene/particles/tutorial/getting_started.html)):

1. **Add Asset**. Either pick a falling-leaves particle preset and edit it, or add a blank **Particle System**.
2. Select the layer, click **Edit**, and in **Material** use **Browse** next to **Albedo**, or drag `sprite_0.png` into the particle editor.
3. If the preset tints its particles, set its colour initializer to white. Otherwise your red petals get recoloured.
4. For "a few petals drifting" rather than "a storm", keep the count and rate low. Rotation and turbulence make them flutter instead of sliding.
5. For variety, add a second particle system using another sprite.

### Clock and audio-reactive bits

- **Clock:** **Add Asset** → the **Clock** preset (a configurable text layer: 12/24h, font, size). It's script-driven, so it only ticks in **Run Preview** or on the desktop, not in the editor ([docs](https://docs.wallpaperengine.io/en/scene/first/assets.html)).
- **Audio:** any property can be bound to the music with SceneScript. The editor's Snippets include **Audio Scale**, which makes a layer pulse with the bass ([docs](https://docs.wallpaperengine.io/en/scene/scenescript/tutorial/audio.html)). For full spectrum bars, use a Workshop asset or a custom SceneScript.

### Template for new wallpapers

`myprojects\_depthwall_template` is a Wallpaper Engine project already set up the way the Edelgard one ended up:
- the image layer with Depth Parallax and Parallax Depth 0/0;
- a "Petals" particle layer with drifting, fluttering physics (normal transparency, Parallax Depth 0/0, pre-simulated so the screen starts populated).

To start a new one:

```powershell
depthwall art.png --sprites
python tools\new_we_project.py "My Wallpaper" --from output\art
```

The script copies the template to a new project with that title and drops `canvas.png`, `depth.png` and the sprites into an `_import` folder inside it. Open the project in Wallpaper Engine and swap those files in:
1. Main image → `canvas.png`.
2. Depth Parallax → Depth Map → `depth.png`.
3. Petals → Edit → Material → Albedo → `sprite_0.png`. If the art has no sprites, hide the Petals layer.

Petal tuning (in the particle editor): emitter **rate** and **max count** set how many petals there are; movement **gravity** sets fall speed (y) and wind (x); **turbulence** speed sets the sway.

The preview GIFs only approximate these effects. They are not WE's actual shader.

## Tests

```powershell
pytest
```

The tests use synthetic images and don't need the depth model.

## Licenses

- This code: yours.
- Depth Anything V2: the **Small** model is Apache-2.0. **Base/Large are CC-BY-NC-4.0 (non-commercial).** That's fine for personal wallpapers and free Workshop uploads. Don't use Large for paid work.
- ONNX exports: [fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX), Apache-2.0 (`licenses/`).
- Upscaler: Real-ESRGAN `x4plus_anime_6B` by Xintao Wang, BSD-3 (`licenses/`). It was converted to ONNX with `tools/export_realesrgan_onnx.py`.
- Your input art belongs to its artists. `inputs/` and `output/` are git-ignored, so it isn't committed by accident.
