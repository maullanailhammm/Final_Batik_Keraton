"""Validated image decoding, integrity checks, and preprocessing for BatikLens.

Matches `codeocean_capsule/code/preprocessing.py` and the original training
notebook (`klasifikasi_batik_keraton_final.ipynb`):
- Decode with OpenCV (`cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION`)
- Convert BGR to RGB
- Resize to 224 x 224 using `cv2.INTER_AREA`
- Cast to float32 in range [0, 255]
- NO CLAHE, NO augmentation, NO external `/ 255` or `preprocess_input`
- Internal normalization is performed by `rescale_minus1_1` inside the model
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

DEFAULT_IMG_SIZE: Tuple[int, int] = (224, 224)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DECODED_PIXELS = 40_000_000  # 40 megapixels safety guard
MIN_IMAGE_DIMENSION = 16


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or decode validation."""


def compute_sha256_file(path: Path | str) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def validate_upload_bytes(
    raw_bytes: bytes,
    filename: str | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_DECODED_PIXELS,
) -> Tuple[int, int]:
    """Validate uploaded bytes before OpenCV decoding.

    Returns (width, height) of the verified image.
    """
    if not raw_bytes:
        raise ImageValidationError("The uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"File size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds the {limit_mb:.0f} MB limit."
        )
    if filename:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported file extension '{ext or '(none)'}'. Upload a JPG, JPEG, or PNG image."
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            width, height = probe.size
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{fmt or 'unknown'}'. Only JPEG and PNG images are accepted."
                )
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f"Image dimensions ({width} × {height}) are too small. "
                    f"Minimum supported dimension is {MIN_IMAGE_DIMENSION} px."
                )
            if width * height > max_pixels:
                raise ImageValidationError(
                    f"Image resolution ({width} × {height} = {width * height:,} pixels) "
                    f"exceeds the {max_pixels:,}-pixel decoding limit."
                )
            probe.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            f"The file could not be read as a valid JPEG or PNG image ({type(exc).__name__})."
        ) from exc

    return int(width), int(height)


def decode_rgb_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes to an HxWx3 uint8 RGB array using OpenCV.

    Matches the validated Code Ocean pipeline (`IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION`).
    """
    if not raw_bytes:
        raise ImageValidationError("Image bytes are empty.")
    compressed = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(
        compressed, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise ImageValidationError("OpenCV could not decode the uploaded image.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ImageValidationError(
            f"Expected a 3-channel image after decoding, got shape {image.shape}."
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_rgb_path(path: Path | str) -> np.ndarray:
    """Decode an image file path to an HxWx3 uint8 RGB array using OpenCV."""
    return decode_rgb_bytes(Path(path).read_bytes())


def preprocess_rgb(
    rgb: np.ndarray,
    size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """Resize RGB uint8 image with OpenCV INTER_AREA and return float32 [0, 255]."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}.")
    resized = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    if resized.shape != (size[0], size[1], 3):
        raise ValueError(
            f"Unexpected resized shape {resized.shape}, expected {(size[0], size[1], 3)}."
        )
    arr = resized.astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Preprocessed image contains NaN or Inf values.")
    if arr.min() < 0.0 or arr.max() > 255.0:
        raise ValueError(
            f"Preprocessed pixel range [{arr.min()}, {arr.max()}] is outside [0, 255]."
        )
    return arr


def prepare_batch_from_bytes(
    raw_bytes: bytes,
    filename: str | None = None,
    size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Validate, decode, and preprocess uploaded bytes into a model input batch.

    Returns:
        batch: float32 array of shape (1, H, W, 3) in [0, 255].
        rgb_preview: uint8 RGB array decoded by OpenCV (for faithful preview).
        original_size: (width, height) tuple from validated image header.
    """
    orig_size = validate_upload_bytes(raw_bytes, filename=filename)
    rgb = decode_rgb_bytes(raw_bytes)
    preprocessed = preprocess_rgb(rgb, size=size)
    batch = np.expand_dims(preprocessed, axis=0)
    return batch, rgb, orig_size


def validate_model_normalization(model) -> dict:
    """Verify the loaded model contains internal Rescaling(1/127.5, offset=-1)."""
    rescaling_layers = [
        layer for layer in model.layers if layer.__class__.__name__ == "Rescaling"
    ]
    if not rescaling_layers:
        raise ValueError(
            "Expected an internal Rescaling layer inside proposed_model.keras "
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
