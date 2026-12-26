"""Model loading, cached metadata access, and inference helpers for BatikLens."""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from .preprocessing import (
    DEFAULT_IMG_SIZE,
    compute_sha256_file,
    prepare_batch_from_bytes,
    validate_model_normalization,
)

APP_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_ROOT / "models"
METADATA_DIR = APP_ROOT / "metadata"
RESEARCH_ASSETS_DIR = APP_ROOT / "research_assets"

MODEL_PATH = MODELS_DIR / "proposed_model.keras"
CLASS_MAPPING_PATH = METADATA_DIR / "class_mapping.json"
MODEL_CONFIG_PATH = METADATA_DIR / "proposed_model_config.json"
EVALUATION_METRICS_PATH = METADATA_DIR / "evaluation_metrics.json"
EXPERIMENT_SUMMARY_PATH = METADATA_DIR / "experiment_summary.csv"
REPRODUCIBILITY_REPORT_PATH = METADATA_DIR / "reproducibility_report.json"
SPLIT_DISTRIBUTION_PATH = METADATA_DIR / "split_distribution.csv"
SPLIT_SUMMARY_PATH = METADATA_DIR / "split_summary.csv"
DATASET_AUDIT_PATH = METADATA_DIR / "dataset_audit_summary.json"


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned by a single image inference."""

    predicted_id: int
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    inference_ms: float
    original_width: int
    original_height: int
    model_name: str
    experiment_id: str
    timestamp_utc: str
    filename: str
    note: str = (
        "Confidence reflects relative softmax probability across the four supported "
        "classes only and is not a guarantee of correctness."
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "timestamp_utc",
                "filename",
                "experiment_id",
                "model_name",
                "predicted_id",
                "predicted_label",
                "confidence",
                "inference_ms",
                "original_width",
                "original_height",
                *[f"prob_{k.lower().replace(' ', '_')}" for k in self.probabilities],
            ]
        )
        writer.writerow(
            [
                self.timestamp_utc,
                self.filename,
                self.experiment_id,
                self.model_name,
                self.predicted_id,
                self.predicted_label,
                f"{self.confidence:.8f}",
                f"{self.inference_ms:.2f}",
                self.original_width,
                self.original_height,
                *[f"{v:.8f}" for v in self.probabilities.values()],
            ]
        )
        return buf.getvalue()


def load_json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_class_mapping(path: Path = CLASS_MAPPING_PATH) -> Tuple[Dict[str, int], List[str]]:
    """Load class mapping JSON and return (mapping, ordered_labels)."""
    mapping = load_json_file(path)
    labels = sorted(mapping, key=mapping.get)
    ids = [int(mapping[label]) for label in labels]
    if ids != list(range(len(labels))):
        raise ValueError(f"Class mapping IDs must be contiguous 0..N-1, got {mapping}.")
    return {str(k): int(v) for k, v in mapping.items()}, labels


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    class_mapping_path: Path = CLASS_MAPPING_PATH,
    config_path: Path = MODEL_CONFIG_PATH,
) -> dict:
    """Load trained Keras model (compile=False) and verify architecture invariants."""
    class_mapping, classes = load_class_mapping(class_mapping_path)
    model_config = load_json_file(config_path)
    model = keras.models.load_model(model_path, compile=False)

    expected_input = (None, 224, 224, 3)
    expected_output = (None, len(classes))
    if tuple(model.input_shape) != expected_input:
        raise ValueError(f"Unexpected input shape {model.input_shape}, expected {expected_input}.")
    if tuple(model.output_shape) != expected_output:
        raise ValueError(f"Unexpected output shape {model.output_shape}, expected {expected_output}.")

    norm_info = validate_model_normalization(model)
    params_total = int(model.count_params())
    params_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    params_non_trainable = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))

    return {
        "model": model,
        "class_mapping": class_mapping,
        "classes": classes,
        "config": model_config,
        "normalization": norm_info,
        "parameters_total": params_total,
        "parameters_trainable": params_trainable,
        "parameters_non_trainable": params_non_trainable,
        "model_sha256": compute_sha256_file(model_path),
    }


def load_research_artifacts() -> dict:
    """Load all read-only research artifacts from streamlit_app/metadata/."""
    return {
        "evaluation_metrics": load_json_file(EVALUATION_METRICS_PATH),
        "reproducibility_report": load_json_file(REPRODUCIBILITY_REPORT_PATH),
        "model_config": load_json_file(MODEL_CONFIG_PATH),
        "dataset_audit": load_json_file(DATASET_AUDIT_PATH),
        "experiment_summary": pd.read_csv(EXPERIMENT_SUMMARY_PATH),
        "split_distribution": pd.read_csv(SPLIT_DISTRIBUTION_PATH),
        "split_summary": pd.read_csv(SPLIT_SUMMARY_PATH),
    }


def predict_from_bytes(
    bundle: dict,
    raw_bytes: bytes,
    filename: str = "uploaded_image",
) -> Tuple[PredictionResult, np.ndarray]:
    """Run full validation, preprocessing, and inference on uploaded image bytes.

    Returns (PredictionResult, rgb_preview_uint8).
    """
    model = bundle["model"]
    classes: List[str] = bundle["classes"]
    config: dict = bundle["config"]
    img_size = (
        int(config.get("input_shape", [DEFAULT_IMG_SIZE[0], DEFAULT_IMG_SIZE[1]])[0]),
        int(config.get("input_shape", [DEFAULT_IMG_SIZE[0], DEFAULT_IMG_SIZE[1]])[1]),
    )

    batch, rgb_preview, (orig_w, orig_h) = prepare_batch_from_bytes(
        raw_bytes, filename=filename, size=img_size
    )

    t0 = time.perf_counter()
    tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
    probs = model(tensor, training=False).numpy()[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if probs.shape != (len(classes),):
        raise RuntimeError(f"Unexpected probability vector shape: {probs.shape}.")
    if not np.isfinite(probs).all():
        raise RuntimeError("Model returned non-finite probabilities.")
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise RuntimeError("Model returned probabilities outside [0, 1].")
    if not np.isclose(float(probs.sum()), 1.0, atol=1e-4):
        raise RuntimeError(f"Probability sum ({probs.sum():.6f}) deviated from 1.0.")

    pred_id = int(np.argmax(probs))
    prob_dict = {label: float(probs[i]) for i, label in enumerate(classes)}

    result = PredictionResult(
        predicted_id=pred_id,
        predicted_label=classes[pred_id],
        confidence=float(probs[pred_id]),
        probabilities=prob_dict,
        inference_ms=float(elapsed_ms),
        original_width=orig_w,
        original_height=orig_h,
        model_name=str(config.get("model", "MobileNetV2")),
        experiment_id=str(config.get("experiment_id", "s1_mobilenetv2")),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        filename=filename,
    )
    return result, rgb_preview
