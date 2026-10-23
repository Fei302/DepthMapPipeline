"""Depth Anything V2 (ONNX) download, session setup and raw inference.

The ONNX exports come from https://github.com/fabio-sim/Depth-Anything-ONNX
(release v2.0.0, dynamic-shape variants). They are downloaded on first use.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

RELEASE = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0"
MODELS = {
    # name: (file, approx MB)
    "small": ("depth_anything_v2_vits_dynamic.onnx", 99),
    "base": ("depth_anything_v2_vitb_dynamic.onnx", 389),
    "large": ("depth_anything_v2_vitl_dynamic.onnx", 1337),
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def model_path(name: str, model_dir: Path | None = None) -> Path:
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}', choose from {list(MODELS)}")
    model_dir = Path(model_dir or os.environ.get("DEPTHWALL_MODELS", DEFAULT_MODEL_DIR))
    return model_dir / MODELS[name][0]


def ensure_model(name: str, model_dir: Path | None = None) -> Path:
    """Return the local path of a model, downloading it if needed."""
    path = model_path(name, model_dir)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASE}/{MODELS[name][0]}"
    tmp = path.with_suffix(".part")
    print(f"Downloading {name} model (~{MODELS[name][1]} MB) from {url}")

    last = [-1]

    def hook(blocks, bsize, total):
        if total > 0:
            pct = min(100, blocks * bsize * 100 // total)
            if pct != last[0]:
                last[0] = pct
                sys.stdout.write(f"\r  {pct:3d}%")
                sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    print()
    tmp.replace(path)
    return path


def _providers_for(device: str):
    import onnxruntime as ort

    available = ort.get_available_providers()
    want = {
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "cpu": ["CPUExecutionProvider"],
    }
    if device == "auto":
        if "CUDAExecutionProvider" in available:
            device = "cuda"
        elif "DmlExecutionProvider" in available:
            device = "dml"
        else:
            device = "cpu"
    if device != "cpu" and want[device][0] not in available:
        pkg = "onnxruntime-gpu[cuda,cudnn]" if device == "cuda" else "onnxruntime-directml"
        raise RuntimeError(
            f"Device '{device}' requested but {want[device][0]} is not available "
            f"(available: {available}). Install {pkg} (and uninstall plain onnxruntime)."
        )
    return device, want[device]


def gpu_total_gb() -> float | None:
    """Total VRAM of GPU 0 via nvidia-smi (ships with the NVIDIA driver), or None."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()[0]
        return float(out) / 1024.0
    except Exception:
        return None


def cuda_options(gpu_mem_gb: float | None = None) -> dict:
    """CUDA EP options that keep ONNX Runtime inside dedicated VRAM.

    On Windows the NVIDIA driver can silently spill GPU allocations into system
    RAM ("shared GPU memory") instead of failing, which makes inference crawl.
    Capping ONNX Runtime's memory arena below the card's VRAM makes it raise an
    allocation error instead, which the depth code catches and retries smaller.
    """
    opts = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
    if gpu_mem_gb is None:
        total = gpu_total_gb()
        # leave room for Windows, Wallpaper Engine itself, and memory outside the arena
        gpu_mem_gb = max(2.0, total - 3.0) if total else None
    if gpu_mem_gb and gpu_mem_gb > 0:
        opts["gpu_mem_limit"] = int(gpu_mem_gb * 1024**3)
    return opts


def create_session(path, device: str = "auto", gpu_mem_gb: float | None = None):
    """ONNX Runtime session on the requested device. Returns (session, device)."""
    import onnxruntime as ort

    device, providers = _providers_for(device)
    if device == "cuda":
        if hasattr(ort, "preload_dlls"):
            # Loads CUDA/cuDNN DLLs installed by onnxruntime-gpu[cuda,cudnn] (or PyTorch).
            try:
                ort.preload_dlls()
            except Exception as e:  # not fatal; ORT may still find them on PATH
                print(f"  note: preload_dlls failed ({e}); relying on system CUDA")
        providers = [("CUDAExecutionProvider", cuda_options(gpu_mem_gb)), "CPUExecutionProvider"]
    opts = ort.SessionOptions()
    # 3 = errors only. Hides harmless warnings such as "Memcpy nodes are added to
    # the graph" (a few small ops run on CPU; negligible cost).
    opts.log_severity_level = 3
    if device == "dml":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers), device


class DepthModel:
    def __init__(self, name: str = "large", device: str = "auto", model_dir: Path | None = None, gpu_mem_gb: float | None = None):
        path = ensure_model(name, model_dir)
        self.name = name
        self.session, self.device = create_session(path, device, gpu_mem_gb)
        self.active = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Run the network at (width, height) (multiples of 14) on an RGB uint8/float image.

        Returns relative inverse depth (larger = nearer) at the input image's resolution.
        """
        h, w = rgb.shape[:2]
        iw, ih = size
        x = rgb.astype(np.float32)
        if rgb.dtype == np.uint8:
            x /= 255.0
        x = cv2.resize(x, (iw, ih), interpolation=cv2.INTER_CUBIC)
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        d = self.session.run(None, {self.input_name: x})[0][0]
        return cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def infer_size(w: int, h: int, short_side: int, max_pixels: int) -> tuple[int, int]:
    """Network input size with the given short side, capped at max_pixels, multiples of 14."""
    s = short_side / min(w, h)
    if w * h * s * s > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
    return max(14, int(round(w * s / 14)) * 14), max(14, int(round(h * s / 14)) * 14)
