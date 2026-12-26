"""Home page for BatikLens."""

from __future__ import annotations

import streamlit as st

from utils.motif_info import MOTIF_INFO, MOTIF_SVGS


def render(artifacts: dict, bundle: dict) -> None:
    eval_data = artifacts["evaluation_metrics"]
    metrics = eval_data["metrics"]
    ds = eval_data["dataset_validation"]
    repro = artifacts["reproducibility_report"]
    classes = bundle["classes"]

    st.markdown(
        """
        <div class="bl-kicker">Universitas Muhammadiyah Malang · Machine Learning Research</div>
        <h1 class="bl-title">BatikLens — Intelligent Batik Motif Classification</h1>
        <p class="bl-subtitle">
          A reproducible computer vision platform for classifying four classical Indonesian
          <em>Batik Keraton</em> motifs using transfer learning with <strong>MobileNetV2</strong>,
          developed and verified through controlled experimentation and Code Ocean evaluation.
        </p>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, _ = st.columns([1.2, 1.3, 2.5])
    with cta_col1:
        if st.button("Open Motif Classifier", type="primary", width="stretch"):
            st.session_state["pending_nav_page"] = "Classifier"
            st.rerun()
    with cta_col2:
        if st.button("Inspect Model Performance", type="secondary", width="stretch"):
            st.session_state["pending_nav_page"] = "Model Performance"
            st.rerun()

    st.markdown('<hr class="bl-rule">', unsafe_allow_html=True)

    # Actual metrics strip pulled from evaluation_metrics.json
    stat_cols = st.columns(4)
    stats = [
        (
            "Holdout Test Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%",
            f"{metrics['correct_predictions']} / {metrics['total_samples']} images correct",
        ),
        (
            "Macro F1-Score",
            f"{metrics['macro_f1'] * 100:.2f}%",
            f"Macro AUC {metrics['macro_auc']:.4f}",
        ),
        (
            "Dataset Audited",
            f"{ds['manifest_total_rows']:,}",
            "1,441 train · 171 val · 187 test",
        ),
        (
            "Reproducibility",
            f"{repro['per_image_comparison']['prediction_agreement_rate'] * 100:.0f}%",
            "187/187 local vs ref match",
        ),
    ]
    for col, (label, value, note) in zip(stat_cols, stats):
        with col:
            st.markdown(
                f"""
                <div class="bl-stat-card">
                  <div class="bl-stat-label">{label}</div>
                  <div class="bl-stat-value">{value}</div>
                  <div class="bl-stat-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<h2 class="bl-section-title">Supported Batik Motifs</h2>', unsafe_allow_html=True)
    st.caption(
        "Minimalist geometric schematics are original vector illustrations for orientation only "
        "(not third-party dataset photographs)."
    )

    motif_cols = st.columns(4)
    for col, label in zip(motif_cols, classes):
        info = MOTIF_INFO[label]
        with col:
            st.markdown(
                f"""
                <div class="bl-motif-card">
                  <div class="bl-svg-frame">{MOTIF_SVGS[label]}</div>
                  <div class="bl-motif-name">{label}</div>
                  <div class="bl-motif-origin">{info['origin']}</div>
                  <p class="bl-motif-text">{info['summary']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<h2 class="bl-section-title">Research Overview</h2>', unsafe_allow_html=True)
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown(
            """
            <div class="bl-plate">
              <p style="margin-top:0;">
                <strong>Research Title:</strong> <em>Batik Keraton Motif Classification Using
                Convolutional Neural Networks and Transfer Learning with Data Augmentation.</em>
              </p>
              <p style="margin-bottom:0;">
                Nine controlled experiments compared a baseline CNN, MobileNetV2, and VGG16
                across three preprocessing scenarios (original images, data augmentation, and
                CLAHE + data augmentation). <strong>MobileNetV2 (Scenario 1 — original RGB
                inputs)</strong> achieved the highest validation accuracy (93.57%) and strongest
                holdout accuracy (90.91%) with only 2.42M parameters, and was selected for
                reproducible evaluation in Code Ocean and local deployment in BatikLens.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="bl-plate-accent">
              <div class="bl-stat-label">Active Model Specification</div>
              <p style="margin:0.3rem 0 0.25rem 0; font-size:0.9rem;">
                <strong>Architecture:</strong> {bundle['config']['model']} (Scenario {bundle['config']['scenario']})<br>
                <strong>Input Tensor:</strong> 224 × 224 × 3 · float32 [0, 255]<br>
                <strong>Normalization:</strong> Internal Rescaling [−1, 1]<br>
                <strong>Parameters:</strong> {bundle['parameters_total']:,} total ({bundle['parameters_trainable']:,} trainable)
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="bl-notice">
          <strong>Interpretation Note:</strong> The 90.91% accuracy reported above is an
          aggregate holdout testing metric across 187 curated Batik Keraton images.
          Individual softmax confidence scores on uploaded images are <em>not</em>
          guarantees of correctness, and non-batik or unsupported motif images will still
          be assigned to one of the four known classes.
        </div>
        """,
        unsafe_allow_html=True,
    )
