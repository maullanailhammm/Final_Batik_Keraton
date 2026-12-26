"""Image decoding, hashing, and preprocessing matching the original notebook.

Pipeline for MobileNetV2 Scenario 1 (proposed_model.keras):
- Color space: RGB decoded via OpenCV (IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION)
- Resize: 224 x 224 using cv2.INTER_AREA
- Dtype: float32
- Value range: [0, 255] (NO external division by 255, NO preprocess_input)
- CLAHE: disabled
- Augmentation: disabled
- Normalization: handled internally by the model's Rescaling(1/127.5, offset=-1) layer
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

DEFAULT_IMG_SIZE: Tuple[int, int] = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def compute_md5(path: Path | str) -> str:
    """Compute hexadecimal MD5 digest of raw file bytes."""
    raw = Path(path).read_bytes()
    return hashlib.md5(raw).hexdigest()


def decode_rgb(path: Path | str) -> np.ndarray:
    """Decode an image file into an HxWx3 uint8 RGB array using OpenCV.

    Matches `decode_rgb` from `klasifikasi_batik_keraton_final.ipynb`, including
    `cv2.IMREAD_IGNORE_ORIENTATION` so EXIF orientation matches training/testing.
    """
    compressed = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    if not compressed.size:
        raise ValueError(f"Image file is empty: {path}")
    image = cv2.imdecode(
        compressed, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise ValueError(f"OpenCV failed to decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def compute_pixel_sha256(rgb: np.ndarray) -> str:
    """Compute pixel SHA-256 matching the original notebook algorithm.

    Hashes little-endian int64 shape bytes concatenated with raw RGB bytes.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected HxWx3 uint8 RGB array, got shape={rgb.shape}, dtype={rgb.dtype}"
        )
    header = np.asarray(rgb.shape, dtype="<i8").tobytes()
    return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def prepare_image_from_rgb(
    rgb: np.ndarray,
    size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    as_float32: bool = True,
) -> np.ndarray:
    """Resize an RGB image with OpenCV INTER_AREA without CLAHE or scaling."""
    resized = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    if resized.shape != (size[0], size[1], 3):
        raise ValueError(
            f"Unexpected resized shape {resized.shape}, expected {(size[0], size[1], 3)}"
        )
    if as_float32:
        arr = resized.astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Preprocessed image contains NaN or Inf values.")
        if arr.min() < 0.0 or arr.max() > 255.0:
            raise ValueError(
                f"Preprocessed pixel range [{arr.min()}, {arr.max()}] outside [0, 255]."
            )
        return arr
    return resized


def prepare_image(
    path: Path | str,
    size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    as_float32: bool = True,
) -> np.ndarray:
    """Decode and preprocess a single image for proposed_model.keras."""
    rgb = decode_rgb(path)
    return prepare_image_from_rgb(rgb, size=size, as_float32=as_float32)


def validate_model_normalization(model) -> dict:
    """Verify the loaded model contains internal Rescaling to [-1, 1].

    Prevents silent double-normalization mismatches during deployment/evaluation.
    """
    rescaling_layers = [
        layer
        for layer in model.layers
        if layer.__class__.__name__ == "Rescaling"
    ]
    if not rescaling_layers:
        raise ValueError(
            "Expected an internal Keras Rescaling layer inside proposed_model.keras "
            "to normalize [0, 255] inputs to [-1, 1]."
        )
    layer = rescaling_layers[0]
    scale = float(np.asarray(layer.scale).item())
    offset = float(np.asarray(layer.offset).item())
    expected_scale = 1.0 / 127.5
    if not np.isclose(scale, expected_scale, rtol=1e-5, atol=1e-7):
        raise ValueError(
            f"Unexpected Rescaling scale={scale} (expected ~{expected_scale})."
        )
    if not np.isclose(offset, -1.0, rtol=1e-5, atol=1e-7):
        raise ValueError(f"Unexpected Rescaling offset={offset} (expected -1.0).")
    return {
        "layer_name": layer.name,
        "layer_class": layer.__class__.__name__,
        "scale": scale,
        "offset": offset,
        "maps_0_255_to": [-1.0, 1.0],
    }
