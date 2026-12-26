"""Reproducible evaluation script for Batik Keraton (MobileNetV2 Scenario 1).

Designed to run both on Code Ocean Linux (/code, /data, /results) and locally
on Windows without hardcoded absolute paths.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
from PIL import Image
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
import tensorflow as tf

from preprocessing import (
    IMAGE_EXTENSIONS,
    compute_md5,
    compute_pixel_sha256,
    decode_rgb,
    prepare_image_from_rgb,
    validate_model_normalization,
)

EXPECTED_TOTAL_TEST = 187
EXPECTED_CLASS_COUNTS = {
    "Kawung": 54,
    "Mega Mendung": 49,
    "Parang": 42,
    "Truntum": 42,
}
DEFAULT_BATCH_SIZE = 32
DEFAULT_ABS_TOL = 1e-5
DEFAULT_METRIC_TOL = 1e-4


def default_data_dir() -> Path:
    env_val = os.environ.get("BATIK_DATA_DIR")
    if env_val:
        return Path(env_val)
    codeocean_data = Path("/data")
    if codeocean_data.is_dir():
        return codeocean_data
    return Path(__file__).resolve().parent.parent / "data"


def default_results_dir() -> Path:
    env_val = os.environ.get("BATIK_RESULTS_DIR")
    if env_val:
        return Path(env_val)
    codeocean_results = Path("/results")
    if codeocean_results.is_dir():
        return codeocean_results
    return Path(__file__).resolve().parent.parent / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate proposed_model.keras on the exact 187-image testing split."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Directory containing model, manifest, reference files, and testing_dataset/.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results_dir(),
        help="Output directory for generated evaluation artifacts.",
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--class-mapping-path", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--ref-metrics-path", type=Path, default=None)
    parser.add_argument("--ref-predictions-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_class_mapping(path: Path) -> Tuple[Dict[str, int], List[str]]:
    mapping = json.loads(path.read_text(encoding="utf-8"))
    labels = sorted(mapping, key=mapping.get)
    ids = [mapping[label] for label in labels]
    if ids != list(range(len(labels))):
        raise ValueError(f"Class mapping IDs must be contiguous 0..N-1, got {mapping}")
    return mapping, labels


def validate_model_config(config: dict, class_mapping: Dict[str, int]) -> None:
    if config.get("input_shape") != [224, 224, 3]:
        raise ValueError(f"Unexpected input_shape in config: {config.get('input_shape')}")
    if config.get("input_dtype") != "float32":
        raise ValueError(f"Unexpected input_dtype in config: {config.get('input_dtype')}")
    if config.get("input_range") != [0, 255]:
        raise ValueError(f"Unexpected input_range in config: {config.get('input_range')}")
    if config.get("clahe_enabled") is not False:
        raise ValueError(
            f"Expected clahe_enabled=False for Scenario 1, got {config.get('clahe_enabled')}"
        )
    if config.get("resize") != "OpenCV INTER_AREA":
        raise ValueError(f"Unexpected resize method in config: {config.get('resize')}")
    if config.get("class_mapping") != class_mapping:
        raise ValueError(
            f"Config class_mapping {config.get('class_mapping')} != {class_mapping}"
        )


def load_and_validate_dataset(
    manifest_path: Path,
    dataset_dir: Path,
    class_mapping: Dict[str, int],
    img_size: Tuple[int, int],
) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    manifest = pd.read_csv(manifest_path)
    required_cols = {
        "relative_path",
        "label",
        "class_id",
        "md5",
        "pixel_sha256",
        "split",
    }
    missing_cols = required_cols - set(manifest.columns)
    if missing_cols:
        raise ValueError(f"Manifest missing columns: {sorted(missing_cols)}")

    test_df = (
        manifest.loc[manifest["split"] == "testing"]
        .sort_values("relative_path")
        .reset_index(drop=True)
    )
    if len(test_df) != EXPECTED_TOTAL_TEST:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_TEST} testing rows in manifest, found {len(test_df)}"
        )

    actual_counts = test_df["label"].value_counts().to_dict()
    if actual_counts != EXPECTED_CLASS_COUNTS:
        raise ValueError(
            f"Unexpected testing distribution: {actual_counts} != {EXPECTED_CLASS_COUNTS}"
        )

    extra_files = []
    if dataset_dir.is_dir():
        manifest_rels = set(test_df["relative_path"].astype(str))
        for p in sorted(dataset_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                rel = p.relative_to(dataset_dir).as_posix()
                if rel not in manifest_rels:
                    extra_files.append(rel)

    missing_files: List[str] = []
    label_mismatches: List[str] = []
    md5_mismatches: List[str] = []
    pixel_sha_mismatches: List[str] = []
    decode_errors: List[str] = []
    images: List[np.ndarray] = []

    for row in test_df.itertuples(index=False):
        rel_path = str(row.relative_path)
        expected_label = str(row.label)
        expected_id = int(row.class_id)
        if class_mapping.get(expected_label) != expected_id:
            label_mismatches.append(rel_path)

        img_path = dataset_dir / Path(*rel_path.split("/"))
        if not img_path.is_file():
            missing_files.append(rel_path)
            continue

        actual_md5 = compute_md5(img_path)
        if actual_md5 != str(row.md5):
            md5_mismatches.append(rel_path)

        try:
            rgb = decode_rgb(img_path)
            actual_px_sha = compute_pixel_sha256(rgb)
            if actual_px_sha != str(row.pixel_sha256):
                pixel_sha_mismatches.append(rel_path)
            arr = prepare_image_from_rgb(rgb, size=img_size, as_float32=True)
            images.append(arr)
        except Exception as exc:
            decode_errors.append(f"{rel_path}: {type(exc).__name__}: {exc}")

    summary = {
        "manifest_total_rows": int(len(manifest)),
        "testing_rows": int(len(test_df)),
        "class_distribution": {k: int(v) for k, v in sorted(actual_counts.items())},
        "missing_files_count": len(missing_files),
        "extra_files_count": len(extra_files),
        "label_mismatch_count": len(label_mismatches),
        "md5_mismatch_count": len(md5_mismatches),
        "pixel_sha256_mismatch_count": len(pixel_sha_mismatches),
        "decode_error_count": len(decode_errors),
        "missing_files": missing_files,
        "extra_files": extra_files,
        "label_mismatches": label_mismatches,
        "md5_mismatches": md5_mismatches,
        "pixel_sha256_mismatches": pixel_sha_mismatches,
        "decode_errors": decode_errors,
    }

    if any(
        [
            missing_files,
            label_mismatches,
            md5_mismatches,
            pixel_sha_mismatches,
            decode_errors,
        ]
    ):
        raise RuntimeError(f"Dataset integrity validation failed: {json.dumps(summary)}")

    x_test = np.stack(images, axis=0)
    if x_test.shape != (EXPECTED_TOTAL_TEST, img_size[0], img_size[1], 3):
        raise ValueError(f"Unexpected input tensor shape: {x_test.shape}")
    if x_test.dtype != np.float32:
        raise ValueError(f"Unexpected input tensor dtype: {x_test.dtype}")

    summary.update(
        {
            "preprocessed_shape": list(x_test.shape),
            "preprocessed_dtype": str(x_test.dtype),
            "preprocessed_min": float(x_test.min()),
            "preprocessed_max": float(x_test.max()),
            "preprocessed_mean": float(x_test.mean()),
            "integrity_verified": True,
        }
    )
    return test_df, x_test, summary


def run_batch_inference(model, x_test: np.ndarray, batch_size: int) -> np.ndarray:
    probs_batches = []
    for start in range(0, len(x_test), batch_size):
        batch = tf.convert_to_tensor(x_test[start : start + batch_size], dtype=tf.float32)
        probs = model(batch, training=False).numpy()
        probs_batches.append(probs)
    probabilities = np.concatenate(probs_batches, axis=0)
    if probabilities.shape != (len(x_test), model.output_shape[-1]):
        raise ValueError(f"Unexpected output probability shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise ValueError("Model output contains NaN or Inf values.")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Model output probabilities outside [0, 1].")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    return probabilities


def compute_all_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: List[str],
) -> Tuple[dict, pd.DataFrame, np.ndarray, dict, pd.DataFrame]:
    class_ids = np.arange(len(classes))
    y_pred = probabilities.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0
    )

    total = len(y_true)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn
    specificity = np.divide(tn, tn + fp, out=np.zeros(len(classes)), where=(tn + fp) != 0)
    accuracy_ovr = (tp + tn) / total

    class_auc = []
    for cid in class_ids:
        binary = y_true == cid
        score = roc_auc_score(binary, probabilities[:, cid])
        class_auc.append(float(score))

    per_class = pd.DataFrame(
        {
            "class_id": class_ids,
            "label": classes,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "support": support,
            "accuracy_ovr": accuracy_ovr,
            "roc_auc_ovr": class_auc,
        }
    )

    metrics = {
        "total_samples": int(total),
        "correct_predictions": int(np.count_nonzero(y_true == y_pred)),
        "incorrect_predictions": int(np.count_nonzero(y_true != y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_specificity": float(specificity.mean()),
    }
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=class_ids, average=avg, zero_division=0
        )
        auc_score = float(
            roc_auc_score(
                y_true, probabilities, labels=class_ids, multi_class="ovr", average=avg
            )
        )
        metrics[f"{avg}_precision"] = float(p)
        metrics[f"{avg}_recall"] = float(r)
        metrics[f"{avg}_f1"] = float(f)
        metrics[f"{avg}_auc"] = auc_score

    loss = keras.losses.SparseCategoricalCrossentropy()(y_true, probabilities)
    metrics["test_loss"] = float(loss.numpy())

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=classes,
        zero_division=0,
        output_dict=True,
    )
    report_rows = []
    for key, val in report_dict.items():
        if isinstance(val, dict):
            report_rows.append(
                {
                    "label": key,
                    "precision": float(val["precision"]),
                    "recall": float(val["recall"]),
                    "f1-score": float(val["f1-score"]),
                    "support": float(val["support"]),
                }
            )
        else:
            report_rows.append(
                {
                    "label": key,
                    "precision": float(val),
                    "recall": float(val),
                    "f1-score": float(val),
                    "support": float(total),
                }
            )
    report_df = pd.DataFrame(report_rows)
    return metrics, per_class, cm, report_dict, report_df


def save_confusion_matrix_plot(
    cm: np.ndarray,
    classes: List[str],
    output_path: Path,
    normalized: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.0), layout="constrained")
    if normalized:
        data = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(data, cmap="Blues", vmin=0.0, vmax=1.0)
        title = "Normalized Confusion Matrix — MobileNetV2 Scenario 1 (n=187)"
    else:
        data = cm
        im = ax.imshow(data, cmap="Blues", vmin=0)
        title = "Confusion Matrix — MobileNetV2 Scenario 1 (n=187)"

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Ground Truth Label")
    ax.set_title(title, fontsize=11, fontweight="bold")

    thresh = data.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = data[i, j]
            text = f"{val:.2%}" if normalized else f"{int(val)}"
            color = "white" if val > thresh else "#1a1a1a"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve_plot(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: List[str],
    macro_auc: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 6.0), layout="constrained")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for cid, label in enumerate(classes):
        binary = (y_true == cid).astype(int)
        fpr, tpr, _ = roc_curve(binary, probabilities[:, cid])
        class_auc = roc_auc_score(binary, probabilities[:, cid])
        ax.plot(
            fpr,
            tpr,
            color=colors[cid % len(colors)],
            linewidth=2.0,
            label=f"{label} (AUC = {class_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1.2, label="Random")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        f"One-vs-Rest ROC Curves — MobileNetV2 Scenario 1 (Macro AUC = {macro_auc:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compare_with_reference(
    actual_metrics: dict,
    actual_cm: np.ndarray,
    actual_preds: pd.DataFrame,
    ref_metrics_path: Path,
    ref_predictions_path: Path,
    prob_columns: List[str],
) -> dict:
    ref_metrics = json.loads(ref_metrics_path.read_text(encoding="utf-8"))
    ref_preds = pd.read_csv(ref_predictions_path)

    compared_metric_keys = [
        "accuracy",
        "macro_specificity",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "macro_auc",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "weighted_auc",
        "test_loss",
    ]
    metric_comparison = {}
    max_metric_abs_diff = 0.0
    for key in compared_metric_keys:
        ref_val = float(ref_metrics[key])
        act_val = float(actual_metrics[key])
        diff = act_val - ref_val
        abs_diff = abs(diff)
        max_metric_abs_diff = max(max_metric_abs_diff, abs_diff)
        metric_comparison[key] = {
            "reference": ref_val,
            "generated": act_val,
            "difference": diff,
            "abs_difference": abs_diff,
            "within_tolerance": bool(abs_diff <= DEFAULT_METRIC_TOL),
        }

    merged = actual_preds.merge(
        ref_preds,
        on="relative_path",
        suffixes=("_gen", "_ref"),
        validate="one_to_one",
    )
    if len(merged) != len(actual_preds) or len(merged) != len(ref_preds):
        raise ValueError(
            f"Prediction alignment mismatch: gen={len(actual_preds)}, "
            f"ref={len(ref_preds)}, merged={len(merged)}"
        )

    gt_match = int((merged["ground_truth_id_gen"] == merged["ground_truth_id_ref"]).sum())
    pred_match_mask = merged["predicted_id_gen"] == merged["predicted_id_ref"]
    pred_match_count = int(pred_match_mask.sum())

    mismatched_images = []
    for row in merged.loc[~pred_match_mask].to_dict("records"):
        mismatched_images.append(
            {
                "relative_path": row["relative_path"],
                "ground_truth_label": row["ground_truth_label_gen"],
                "reference_predicted_label": row["predicted_label_ref"],
                "generated_predicted_label": row["predicted_label_gen"],
                "reference_confidence": float(row["confidence_ref"]),
                "generated_confidence": float(row["confidence_gen"]),
            }
        )

    prob_diffs = {}
    overall_max_prob_diff = 0.0
    all_prob_abs_diffs = []
    for col in prob_columns:
        diff_arr = np.abs(
            merged[f"{col}_gen"].to_numpy(dtype=np.float64)
            - merged[f"{col}_ref"].to_numpy(dtype=np.float64)
        )
        max_d = float(diff_arr.max())
        mean_d = float(diff_arr.mean())
        overall_max_prob_diff = max(overall_max_prob_diff, max_d)
        all_prob_abs_diffs.append(diff_arr)
        prob_diffs[col] = {"max_abs_diff": max_d, "mean_abs_diff": mean_d}

    overall_mean_prob_diff = float(np.concatenate(all_prob_abs_diffs).mean())
    conf_diff = np.abs(
        merged["confidence_gen"].to_numpy(dtype=np.float64)
        - merged["confidence_ref"].to_numpy(dtype=np.float64)
    )

    ref_cm = confusion_matrix(
        ref_preds["ground_truth_id"].to_numpy(),
        ref_preds["predicted_id"].to_numpy(),
        labels=[0, 1, 2, 3],
    )
    cm_exact_match = bool(np.array_equal(actual_cm, ref_cm))

    return {
        "artifact_type": "reproducibility_comparison",
        "reference_sources": {
            "metrics_file": ref_metrics_path.name,
            "predictions_file": ref_predictions_path.name,
            "experiment_id": ref_metrics.get("experiment_id"),
            "model": ref_metrics.get("model"),
            "scenario": ref_metrics.get("scenario"),
            "runtime_session": ref_metrics.get("runtime_session"),
        },
        "tolerances": {
            "probability_abs_tol": DEFAULT_ABS_TOL,
            "metric_abs_tol": DEFAULT_METRIC_TOL,
        },
        "metrics_comparison": metric_comparison,
        "max_metric_abs_difference": float(max_metric_abs_diff),
        "all_metrics_within_tolerance": bool(max_metric_abs_diff <= DEFAULT_METRIC_TOL),
        "confusion_matrix_exact_match": cm_exact_match,
        "reference_confusion_matrix": ref_cm.tolist(),
        "generated_confusion_matrix": actual_cm.tolist(),
        "per_image_comparison": {
            "total_images": int(len(merged)),
            "ground_truth_exact_matches": gt_match,
            "predicted_label_exact_matches": pred_match_count,
            "predicted_label_mismatches": len(mismatched_images),
            "prediction_agreement_rate": float(pred_match_count / len(merged)),
            "max_confidence_abs_diff": float(conf_diff.max()),
            "mean_confidence_abs_diff": float(conf_diff.mean()),
            "max_probability_abs_diff": float(overall_max_prob_diff),
            "mean_probability_abs_diff": float(overall_mean_prob_diff),
            "per_class_probability_diffs": prob_diffs,
            "probabilities_within_tolerance": bool(
                overall_max_prob_diff <= DEFAULT_ABS_TOL
            ),
            "mismatched_images": mismatched_images,
        },
        "exact_classification_reproduced": bool(
            pred_match_count == len(merged) and cm_exact_match
        ),
        "strict_numerical_reproduced": bool(
            pred_match_count == len(merged)
            and cm_exact_match
            and overall_max_prob_diff <= DEFAULT_ABS_TOL
            and max_metric_abs_diff <= DEFAULT_METRIC_TOL
        ),
    }


def collect_environment_info(data_dir: Path, results_dir: Path) -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "python_executable": sys.executable,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "matplotlib": matplotlib.__version__,
        "matplotlib_backend": matplotlib.get_backend(),
        "logical_cpus": os.cpu_count(),
        "tensorflow_gpus": [g.name for g in tf.config.list_physical_devices("GPU")],
        "paths_used": {
            "data_dir": str(data_dir),
            "results_dir": str(results_dir),
        },
    }


def main() -> None:
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    args = parse_args()
    data_dir = args.data_dir
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model_path or (data_dir / "proposed_model.keras")
    config_path = args.config_path or (data_dir / "proposed_model_config.json")
    class_mapping_path = args.class_mapping_path or (data_dir / "class_mapping.json")
    manifest_path = args.manifest_path or (data_dir / "dataset_split.csv")
    dataset_dir = args.dataset_dir or (data_dir / "testing_dataset")
    ref_metrics_path = args.ref_metrics_path or (data_dir / "reference_metrics.json")
    ref_predictions_path = args.ref_predictions_path or (
        data_dir / "reference_predictions.csv"
    )

    print("=== Batik Keraton Reproducible Evaluation (MobileNetV2 Scenario 1) ===")
    print(f"Data dir   : {data_dir}")
    print(f"Results dir: {results_dir}")

    # 1. Load metadata & validate config
    class_mapping, classes = load_class_mapping(class_mapping_path)
    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_model_config(model_config, class_mapping)
    img_size = (int(model_config["input_shape"][0]), int(model_config["input_shape"][1]))
    prob_columns = [f"prob_{label.lower().replace(' ', '_')}" for label in classes]

    # 2. Load model (compile=False) & verify architecture + internal normalization
    model = keras.models.load_model(model_path, compile=False)
    if tuple(model.input_shape) != (None, 224, 224, 3):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")
    if tuple(model.output_shape) != (None, len(classes)):
        raise ValueError(f"Unexpected model output shape: {model.output_shape}")
    norm_info = validate_model_normalization(model)
    params_total = int(model.count_params())
    params_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    params_non_trainable = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    print(
        f"Loaded model '{model.name}' | input={model.input_shape} | "
        f"output={model.output_shape} | params={params_total}"
    )

    # 3. Validate all 187 testing images & apply original preprocessing
    test_df, x_test, dataset_summary = load_and_validate_dataset(
        manifest_path=manifest_path,
        dataset_dir=dataset_dir,
        class_mapping=class_mapping,
        img_size=img_size,
    )
    print(
        f"Validated testing dataset: {dataset_summary['testing_rows']} images "
        f"| distribution={dataset_summary['class_distribution']} | hashes OK"
    )

    # 4. Run actual batch inference
    t_inf0 = time.perf_counter()
    probabilities = run_batch_inference(model, x_test, batch_size=args.batch_size)
    inference_seconds = time.perf_counter() - t_inf0
    prob_sum_max_error = float(np.abs(probabilities.sum(axis=1) - 1.0).max())
    print(
        f"Inference complete in {inference_seconds:.2f}s | "
        f"max |sum(p)-1| = {prob_sum_max_error:.3e}"
    )

    # 5. Compute metrics & build prediction DataFrame
    y_true = test_df["class_id"].to_numpy(dtype=np.int32)
    y_pred = probabilities.argmax(axis=1)
    metrics, per_class_df, cm, report_dict, report_df = compute_all_metrics(
        y_true=y_true, probabilities=probabilities, classes=classes
    )

    predictions_df = (
        test_df[["relative_path", "label", "class_id"]]
        .rename(columns={"label": "ground_truth_label", "class_id": "ground_truth_id"})
        .reset_index(drop=True)
    )
    predictions_df = predictions_df.assign(
        experiment_id=model_config["experiment_id"],
        model_id=model_config["model_id"],
        model=model_config["model"],
        scenario=int(model_config["scenario"]),
        predicted_id=y_pred,
        predicted_label=np.asarray(classes)[y_pred],
        confidence=probabilities.max(axis=1),
        correct=(y_true == y_pred),
    )
    for idx, col in enumerate(prob_columns):
        predictions_df[col] = probabilities[:, idx]

    cm_df = pd.DataFrame(cm, columns=classes)
    cm_df["ground_truth"] = classes

    # 6. Compare against original reference artifacts
    repro_report = compare_with_reference(
        actual_metrics=metrics,
        actual_cm=cm,
        actual_preds=predictions_df,
        ref_metrics_path=ref_metrics_path,
        ref_predictions_path=ref_predictions_path,
        prob_columns=prob_columns,
    )

    # 7. Save all evaluation outputs
    per_class_export = per_class_df.assign(
        experiment_id=model_config["experiment_id"],
        model=model_config["model"],
        scenario=int(model_config["scenario"]),
    )
    per_class_export.to_csv(results_dir / "per_class_metrics.csv", index=False)
    report_df.to_csv(results_dir / "classification_report.csv", index=False)
    cm_df.to_csv(results_dir / "confusion_matrix.csv", index=False)
    predictions_df.to_csv(results_dir / "predictions.csv", index=False)

    save_confusion_matrix_plot(
        cm, classes, results_dir / "confusion_matrix.png", normalized=False
    )
    save_confusion_matrix_plot(
        cm, classes, results_dir / "confusion_matrix_normalized.png", normalized=True
    )
    save_roc_curve_plot(
        y_true,
        probabilities,
        classes,
        macro_auc=metrics["macro_auc"],
        output_path=results_dir / "roc_curve.png",
    )

    total_seconds = time.perf_counter() - t0
    eval_payload = {
        "artifact_type": "generated_evaluation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "started_utc": started_utc,
        "experiment_id": model_config["experiment_id"],
        "model_id": model_config["model_id"],
        "model": model_config["model"],
        "scenario": int(model_config["scenario"]),
        "model_info": {
            "keras_model_name": model.name,
            "input_shape": list(model.input_shape),
            "output_shape": list(model.output_shape),
            "parameters_total": params_total,
            "parameters_trainable": params_trainable,
            "parameters_non_trainable": params_non_trainable,
            "internal_normalization": norm_info,
        },
        "preprocessing": {
            "color_space": "RGB (OpenCV imdecode IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION)",
            "resize": "224x224 (cv2.INTER_AREA)",
            "dtype": "float32",
            "input_range": [0, 255],
            "clahe_enabled": False,
            "augmentation_enabled": False,
            "external_normalization": False,
        },
        "dataset_validation": dataset_summary,
        "inference": {
            "batch_size": int(args.batch_size),
            "inference_seconds": float(inference_seconds),
            "total_runtime_seconds": float(total_seconds),
            "probability_sum_max_abs_error": prob_sum_max_error,
        },
        "metrics": metrics,
        "per_class_metrics": per_class_df.to_dict("records"),
        "confusion_matrix": {
            "labels": classes,
            "matrix": cm.tolist(),
        },
        "classification_report": report_dict,
    }
    write_json(results_dir / "evaluation_metrics.json", eval_payload)
    write_json(results_dir / "reproducibility_report.json", repro_report)
    write_json(
        results_dir / "environment_info.json",
        collect_environment_info(data_dir=data_dir, results_dir=results_dir),
    )

    # 8. Print concise summary
    print("\n--- Evaluation Metrics (Generated) ---")
    print(f"Samples     : {metrics['total_samples']}")
    print(
        f"Correct/Err : {metrics['correct_predictions']} / {metrics['incorrect_predictions']}"
    )
    print(f"Accuracy    : {metrics['accuracy']:.6f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Macro Prec  : {metrics['macro_precision']:.6f}")
    print(f"Macro Recall: {metrics['macro_recall']:.6f}")
    print(f"Macro F1    : {metrics['macro_f1']:.6f}")
    print(f"Macro Spec  : {metrics['macro_specificity']:.6f}")
    print(f"Macro AUC   : {metrics['macro_auc']:.6f}")
    print(f"Weighted F1 : {metrics['weighted_f1']:.6f}")
    print(f"Test Loss   : {metrics['test_loss']:.6f}")

    pic = repro_report["per_image_comparison"]
    print("\n--- Reproducibility vs Reference Artifacts ---")
    print(
        f"Label match : {pic['predicted_label_exact_matches']}/{pic['total_images']} "
        f"({pic['prediction_agreement_rate']*100:.2f}%)"
    )
    print(f"CM match    : {repro_report['confusion_matrix_exact_match']}")
    print(f"Max prob |d|: {pic['max_probability_abs_diff']:.3e}")
    print(f"Max metr |d|: {repro_report['max_metric_abs_difference']:.3e}")
    print(f"Strict pass : {repro_report['strict_numerical_reproduced']}")
    print(f"Outputs saved to: {results_dir}")


if __name__ == "__main__":
    main()
