"""Integration tests for BatikLens model loading, hash preservation, and inference.

Run from the project root with:
    .venv-deploy/Scripts/python.exe -m unittest streamlit_app/tests/test_inference.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
APP_ROOT = PROJECT_ROOT / "streamlit_app"
CODEOCEAN_DATA = PROJECT_ROOT / "codeocean_capsule" / "data"
TEST_DATASET_DIR = CODEOCEAN_DATA / "testing_dataset"
REF_PREDS_PATH = CODEOCEAN_DATA / "reference_predictions.csv"
ORIG_MODEL_PATH = CODEOCEAN_DATA / "proposed_model.keras"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from utils.inference import (  # noqa: E402
    MODEL_PATH,
    load_model_bundle,
    load_research_artifacts,
    predict_from_bytes,
)
from utils.preprocessing import compute_sha256_file  # noqa: E402


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle()
        cls.ref_preds = pd.read_csv(REF_PREDS_PATH)

    def test_model_sha256_matches_codeocean_original(self) -> None:
        orig_hash = compute_sha256_file(ORIG_MODEL_PATH)
        app_hash = compute_sha256_file(MODEL_PATH)
        self.assertEqual(app_hash, orig_hash)
        self.assertEqual(self.bundle["model_sha256"], orig_hash)

    def test_model_architecture_and_internal_normalization(self) -> None:
        model = self.bundle["model"]
        self.assertEqual(tuple(model.input_shape), (None, 224, 224, 3))
        self.assertEqual(tuple(model.output_shape), (None, 4))
        self.assertEqual(self.bundle["parameters_total"], 2422468)
        self.assertEqual(self.bundle["parameters_trainable"], 164484)
        self.assertEqual(self.bundle["parameters_non_trainable"], 2257984)
        self.assertEqual(self.bundle["normalization"]["layer_class"], "Rescaling")
        self.assertAlmostEqual(self.bundle["normalization"]["offset"], -1.0, places=6)

    def test_class_mapping_loaded_from_json(self) -> None:
        expected = {
            "Kawung": 0,
            "Mega Mendung": 1,
            "Parang": 2,
            "Truntum": 3,
        }
        self.assertEqual(self.bundle["class_mapping"], expected)
        self.assertEqual(self.bundle["classes"], ["Kawung", "Mega Mendung", "Parang", "Truntum"])

    def test_research_artifacts_load_and_match_reference(self) -> None:
        artifacts = load_research_artifacts()
        metrics = artifacts["evaluation_metrics"]["metrics"]
        self.assertEqual(metrics["total_samples"], 187)
        self.assertEqual(metrics["correct_predictions"], 170)
        self.assertEqual(metrics["incorrect_predictions"], 17)
        self.assertAlmostEqual(metrics["accuracy"], 170 / 187, places=6)
        self.assertEqual(len(artifacts["experiment_summary"]), 9)

    def test_predictions_match_reference_for_all_four_classes(self) -> None:
        prob_cols = ["prob_kawung", "prob_mega_mendung", "prob_parang", "prob_truntum"]
        for label in ["Kawung", "Mega Mendung", "Parang", "Truntum"]:
            row = self.ref_preds.loc[
                (self.ref_preds["ground_truth_label"] == label)
                & (self.ref_preds["correct"] == True)  # noqa: E712
            ].iloc[0]
            rel_path = str(row["relative_path"])
            img_path = TEST_DATASET_DIR / Path(*rel_path.split("/"))
            raw = img_path.read_bytes()

            result, rgb_preview = predict_from_bytes(
                self.bundle, raw_bytes=raw, filename=img_path.name
            )
            self.assertEqual(rgb_preview.ndim, 3)
            self.assertEqual(len(result.probabilities), 4)
            probs = np.array(list(result.probabilities.values()), dtype=np.float64)
            self.assertTrue(np.isfinite(probs).all())
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
            self.assertEqual(result.predicted_label, str(row["predicted_label"]))
            self.assertEqual(result.predicted_id, int(row["predicted_id"]))

            ref_vec = np.array([float(row[c]) for c in prob_cols], dtype=np.float64)
            max_diff = float(np.abs(probs - ref_vec).max())
            self.assertLess(max_diff, 1e-5, f"{rel_path}: max_diff={max_diff}")

            # Verify JSON and CSV export formats
            parsed = json.loads(result.to_json())
            self.assertEqual(parsed["predicted_label"], result.predicted_label)
            csv_text = result.to_csv()
            self.assertIn(result.predicted_label, csv_text)


if __name__ == "__main__":
    unittest.main()
