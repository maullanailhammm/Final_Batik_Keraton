"""Unit tests for BatikLens preprocessing and upload validation.

Run from the project root with:
    .venv-deploy/Scripts/python.exe -m unittest streamlit_app/tests/test_preprocessing.py -v
"""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_ROOT = PROJECT_ROOT / "streamlit_app"
CODEOCEAN_CODE = PROJECT_ROOT / "codeocean_capsule" / "code"
TEST_DATASET_DIR = PROJECT_ROOT / "codeocean_capsule" / "data" / "testing_dataset"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from utils.preprocessing import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    MAX_UPLOAD_BYTES,
    ImageValidationError,
    decode_rgb_bytes,
    prepare_batch_from_bytes,
    preprocess_rgb,
    validate_upload_bytes,
)


def _make_png_bytes(width: int = 300, height: int = 240, color=(120, 80, 40)) -> bytes:
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestPreprocessing(unittest.TestCase):
    def test_valid_png_batch_shape_dtype_range(self) -> None:
        raw = _make_png_bytes(320, 260, color=(200, 100, 50))
        batch, rgb, orig_size = prepare_batch_from_bytes(raw, filename="sample.png")
        self.assertEqual(orig_size, (320, 260))
        self.assertEqual(rgb.shape, (260, 320, 3))
        self.assertEqual(batch.shape, (1, DEFAULT_IMG_SIZE[0], DEFAULT_IMG_SIZE[1], 3))
        self.assertEqual(batch.dtype, np.float32)
        # Ensure pixel range is [0, 255] and NOT pre-scaled to [0, 1] or [-1, 1]
        self.assertAlmostEqual(float(batch[0, 0, 0, 0]), 200.0, places=3)
        self.assertAlmostEqual(float(batch[0, 0, 0, 1]), 100.0, places=3)
        self.assertAlmostEqual(float(batch[0, 0, 0, 2]), 50.0, places=3)

    def test_matches_codeocean_preprocessing_exactly(self) -> None:
        sample = next((TEST_DATASET_DIR / "Kawung").glob("*.jpg"))
        if str(CODEOCEAN_CODE) not in sys.path:
            sys.path.insert(0, str(CODEOCEAN_CODE))
        import preprocessing as co_prep  # type: ignore

        raw = sample.read_bytes()
        app_batch, _, _ = prepare_batch_from_bytes(raw, filename=sample.name)
        co_arr = co_prep.prepare_image(sample, size=DEFAULT_IMG_SIZE, as_float32=True)
        np.testing.assert_array_equal(app_batch[0], co_arr)

    def test_rejects_empty_bytes(self) -> None:
        with self.assertRaises(ImageValidationError):
            validate_upload_bytes(b"", filename="empty.jpg")

    def test_rejects_corrupted_bytes(self) -> None:
        with self.assertRaises(ImageValidationError):
            prepare_batch_from_bytes(b"not-a-real-image-data", filename="fake.jpg")

    def test_rejects_unsupported_extension(self) -> None:
        raw = _make_png_bytes()
        with self.assertRaises(ImageValidationError):
            validate_upload_bytes(raw, filename="sample.bmp")

    def test_rejects_unsupported_actual_format_disguised_as_jpg(self) -> None:
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="BMP")
        with self.assertRaises(ImageValidationError):
            validate_upload_bytes(buf.getvalue(), filename="disguised.jpg")

    def test_rejects_oversized_upload(self) -> None:
        with self.assertRaises(ImageValidationError):
            validate_upload_bytes(b"x" * (MAX_UPLOAD_BYTES + 1), filename="big.jpg")

    def test_rejects_tiny_image(self) -> None:
        raw = _make_png_bytes(8, 8)
        with self.assertRaises(ImageValidationError):
            validate_upload_bytes(raw, filename="tiny.png")

    def test_rgb_channel_order_preserved(self) -> None:
        raw = _make_png_bytes(40, 40, color=(255, 0, 0))
        rgb = decode_rgb_bytes(raw)
        self.assertEqual(tuple(int(c) for c in rgb[20, 20]), (255, 0, 0))
        proc = preprocess_rgb(rgb)
        self.assertEqual(proc.shape, (224, 224, 3))
        self.assertEqual(proc.dtype, np.float32)

    def test_opencv_inter_area_used_for_resizing(self) -> None:
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, size=(311, 277, 3), dtype=np.uint8)
        expected = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        actual = preprocess_rgb(rgb, size=(224, 224))
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
