"""Model Performance page backed by actual evaluation artifacts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.inference import RESEARCH_ASSETS_DIR
from utils.visualization import plot_experiment_comparison, plot_per_class_metrics


def render(artifacts: dict, bundle: dict) -> None:
    eval_data = artifacts["evaluation_metrics"]
    metrics = eval_data["metrics"]
    per_class_df = pd.DataFrame(eval_data["per_class_metrics"])
    exp_df: pd.DataFrame = artifacts["experiment_summary"]
    repro = artifacts["reproducibility_report"]

    st.markdown(
        """
        <div class="bl-kicker">Verified Holdout Evaluation · n = 187</div>
        <h1 class="bl-title">Model Performance</h1>
        <p class="bl-subtitle">
          All figures below are read directly from the validated evaluation artifacts
          (<code>evaluation_metrics.json</code>, <code>experiment_summary.csv</code>,
          and <code>reproducibility_report.json</code>) for
          <strong>MobileNetV2 (Scenario 1)</strong>.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="bl-rule">', unsafe_allow_html=True)

    # Top row metrics
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    cards = [
        ("Accuracy", f"{metrics['accuracy'] * 100:.2f}%", f"{metrics['correct_predictions']}/{metrics['total_samples']}"),
        ("Macro Prec", f"{metrics['macro_precision'] * 100:.2f}%", "Unweighted avg"),
        ("Macro Recall", f"{metrics['macro_recall'] * 100:.2f}%", "Unweighted avg"),
        ("Macro F1", f"{metrics['macro_f1'] * 100:.2f}%", "Unweighted avg"),
        ("Specificity", f"{metrics['macro_specificity'] * 100:.2f}%", "Macro OVR"),
        ("Macro AUC", f"{metrics['macro_auc']:.4f}", f"Loss {metrics['test_loss']:.4f}"),
    ]
    for col, (lbl, val, note) in zip([c1, c2, c3, c4, c5, c6], cards):
        with col:
            st.markdown(
                f"""
                <div class="bl-stat-card">
                  <div class="bl-stat-label">{lbl}</div>
                  <div class="bl-stat-value" style="font-size:1.38rem;">{val}</div>
                  <div class="bl-stat-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<h2 class="bl-section-title">Confusion Matrices & ROC Curve</h2>', unsafe_allow_html=True)
    img_tabs = st.tabs(["Confusion Matrix (Counts)", "Normalized Confusion Matrix", "ROC Curve (One-vs-Rest)"])
    with img_tabs[0]:
        st.image(
            str(RESEARCH_ASSETS_DIR / "confusion_matrix.png"),
            caption="Generated holdout confusion matrix (MobileNetV2 Scenario 1, n = 187).",
            width="stretch",
        )
    with img_tabs[1]:
        st.image(
            str(RESEARCH_ASSETS_DIR / "confusion_matrix_normalized.png"),
            caption="Row-normalized holdout confusion matrix showing per-class recall.",
            width="stretch",
        )
    with img_tabs[2]:
        st.image(
            str(RESEARCH_ASSETS_DIR / "roc_curve.png"),
            caption=f"One-vs-Rest ROC curves (Macro AUC = {metrics['macro_auc']:.4f}).",
            width="stretch",
        )

    st.markdown('<h2 class="bl-section-title">Per-Class Performance</h2>', unsafe_allow_html=True)
    st.plotly_chart(plot_per_class_metrics(per_class_df), width="stretch")

    display_pc = per_class_df[
        ["class_id", "label", "support", "tp", "tn", "fp", "fn", "precision", "recall", "f1", "specificity", "accuracy_ovr", "roc_auc_ovr"]
    ].copy()
    display_pc.columns = [
        "ID", "Motif", "Support", "TP", "TN", "FP", "FN",
        "Precision", "Recall", "F1", "Specificity", "OVR Acc", "OVR AUC",
    ]
    for col in ["Precision", "Recall", "F1", "Specificity", "OVR Acc", "OVR AUC"]:
        display_pc[col] = display_pc[col].map(lambda v: f"{v:.4f}")
    st.dataframe(display_pc, width="stretch", hide_index=True)

    st.markdown('<h2 class="bl-section-title">Nine-Experiment Comparison (CNN · MobileNetV2 · VGG16)</h2>', unsafe_allow_html=True)
    metric_choice = st.selectbox(
        "Metric to compare across scenarios",
        options=["accuracy", "macro_f1", "macro_auc", "validation_accuracy"],
        format_func=lambda k: {
            "accuracy": "Holdout Test Accuracy",
            "macro_f1": "Holdout Macro F1-score",
            "macro_auc": "Holdout Macro ROC-AUC",
            "validation_accuracy": "Validation Accuracy (used for model selection)",
        }[k],
    )
    st.plotly_chart(plot_experiment_comparison(exp_df, metric_choice), width="stretch")

    exp_table = exp_df[
        ["experiment_id", "model", "scenario", "parameters_total", "validation_accuracy", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc", "test_loss"]
    ].copy()
    exp_table.columns = [
        "ID", "Model", "Scenario", "Params", "Val Acc", "Test Acc",
        "Macro Prec", "Macro Rec", "Macro F1", "Macro AUC", "Test Loss",
    ]
    for col in ["Val Acc", "Test Acc", "Macro Prec", "Macro Rec", "Macro F1", "Macro AUC", "Test Loss"]:
        exp_table[col] = exp_table[col].map(lambda v: f"{v:.4f}")
    st.dataframe(exp_table, width="stretch", hide_index=True)

    st.markdown('<h2 class="bl-section-title">Reproducibility Summary</h2>', unsafe_allow_html=True)
    pic = repro["per_image_comparison"]
    st.markdown(
        f"""
        <div class="bl-plate-accent">
          <p style="margin:0; font-size:0.92rem; line-height:1.6;">
            <strong>Prediction agreement vs original experiment:</strong>
            {pic['predicted_label_exact_matches']} / {pic['total_images']} images
            ({pic['prediction_agreement_rate'] * 100:.2f}%)<br>
            <strong>Confusion matrix exact match:</strong> {repro['confusion_matrix_exact_match']}<br>
            <strong>Max metric abs difference:</strong> <span class="bl-mono">{repro['max_metric_abs_difference']:.3e}</span><br>
            <strong>Max probability abs difference:</strong> <span class="bl-mono">{pic['max_probability_abs_diff']:.3e}</span><br>
            <strong>Errors on holdout test set:</strong> {metrics['incorrect_predictions']} misclassified images
            (lowest recall on <em>Kawung</em> at {per_class_df.loc[per_class_df['label'] == 'Kawung', 'recall'].iloc[0] * 100:.2f}%).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
