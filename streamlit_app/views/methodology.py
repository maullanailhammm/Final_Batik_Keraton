"""Research Methodology page grounded in actual experiment metadata."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.visualization import plot_split_distribution


def render(artifacts: dict, bundle: dict) -> None:
    audit = artifacts["dataset_audit"]
    split_dist: pd.DataFrame = artifacts["split_distribution"]
    split_summary: pd.DataFrame = artifacts["split_summary"]
    cfg: dict = artifacts["model_config"]
    exp_df: pd.DataFrame = artifacts["experiment_summary"]

    st.markdown(
        """
        <div class="bl-kicker">Experimental Protocol & Reproducibility</div>
        <h1 class="bl-title">Research Methodology</h1>
        <p class="bl-subtitle">
          End-to-end summary of the audited dataset, similarity-aware splitting,
          preprocessing pipeline, transfer learning architectures, selection protocol,
          and reproducible evaluation.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="bl-rule">', unsafe_allow_html=True)

    st.markdown('<h2 class="bl-section-title">1. Dataset Source & Integrity Audit</h2>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="bl-plate">
              <p style="margin-top:0;">
                The study uses <strong>Dataset Batik Keraton (Version 1)</strong> from
                <a href="https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton" target="_blank">Kaggle</a>,
                comprising <strong>{audit['usable_unique']:,} usable unique images</strong> across four
                motif classes: <em>Kawung</em> (506), <em>Mega Mendung</em> (472),
                <em>Parang</em> (426), and <em>Truntum</em> (395).
              </p>
              <ul style="margin-bottom:0; font-size:0.9rem; line-height:1.55;">
                <li>Exact MD5 duplicate groups: <strong>{audit['exact_md5_groups_raw']}</strong></li>
                <li>Exact decoded RGB duplicate groups: <strong>{audit['exact_rgb_groups_readable']}</strong></li>
                <li>Near-duplicate pHash candidate pairs (Hamming ≤ 4): <strong>{audit['near_duplicate_candidates']}</strong></li>
                <li>Connected similarity groups formed: <strong>{audit['similarity_groups']:,}</strong> ({audit['non_singleton_similarity_groups']} multi-image groups)</li>
                <li>Cross-label candidate pairs: <strong>{audit['cross_label_candidate_pairs']}</strong></li>
                <li>Unique original image resolutions: <strong>{audit['unique_original_dimensions']}</strong></li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        sum_disp = split_summary.copy()
        sum_disp["image_share"] = sum_disp["image_share"].map(lambda v: f"{v * 100:.2f}%")
        sum_disp["group_share"] = sum_disp["group_share"].map(lambda v: f"{v * 100:.2f}%")
        sum_disp.columns = ["Split", "Images", "Image Share", "Groups", "Group Share"]
        st.dataframe(sum_disp, width="stretch", hide_index=True)

    st.plotly_chart(plot_split_distribution(split_dist), width="stretch")

    st.markdown('<h2 class="bl-section-title">2. Data Splitting Strategy</h2>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="bl-plate">
          To prevent near-duplicate leakage between partitions, connected perceptual-hash
          (pHash) components were kept together as atomic splitting units. Stratified
          splitting (seed <code>42</code>, target ratio 80% / 10% / 10%) assigned groups
          into <strong>1,441 training</strong>, <strong>171 validation</strong>, and
          <strong>187 testing</strong> images with zero cross-split pHash pairs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<h2 class="bl-section-title">3. Preprocessing Pipeline</h2>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="bl-plate">
          <ol style="margin:0 0 0 1.15rem; font-size:0.92rem; line-height:1.65;">
            <li><strong>Decoding:</strong> OpenCV <code>imdecode</code> with <code>IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION</code>, converted BGR → RGB.</li>
            <li><strong>Resizing:</strong> Down/up-sampled to <strong>224 × 224</strong> using <code>cv2.INTER_AREA</code>.</li>
            <li><strong>Input tensor:</strong> <code>float32</code> in range <strong>[0, 255]</strong>; no external division by 255 and no external <code>preprocess_input</code>.</li>
            <li><strong>In-model normalization:</strong> Each architecture applies its own internal layer (<code>[0, 1]</code> for CNN, <code>[−1, 1]</code> via <code>Rescaling(1/127.5, offset=-1)</code> for MobileNetV2, BGR ImageNet centering for VGG16).</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<h2 class="bl-section-title">4. Architectures & Experimental Scenarios</h2>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            """
            <div class="bl-plate">
              <div class="bl-stat-label">Three Architectures</div>
              <ul style="margin:0.35rem 0 0 1.1rem; font-size:0.9rem; line-height:1.6;">
                <li><strong>Baseline CNN:</strong> 3 Conv–MaxPool blocks (32, 64, 128), Flatten, Dense(128), Dropout(0.5), Softmax(4); LR <code>1e-3</code>; 12,938,948 params.</li>
                <li><strong>MobileNetV2 (frozen ImageNet):</strong> GlobalAveragePooling2D, Dense(128), Dropout(0.5), Softmax(4); LR <code>1e-4</code>; 2,422,468 params (164,484 trainable).</li>
                <li><strong>VGG16 (frozen ImageNet):</strong> GlobalAveragePooling2D, Dense(128), Dropout(0.5), Softmax(4); LR <code>1e-4</code>; 14,780,868 params (66,180 trainable).</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="bl-plate">
              <div class="bl-stat-label">Three Preprocessing Scenarios</div>
              <ul style="margin:0.35rem 0 0 1.1rem; font-size:0.9rem; line-height:1.6;">
                <li><strong>Scenario 1 — Original:</strong> Resized RGB images only (no CLAHE, no augmentation).</li>
                <li><strong>Scenario 2 — Augmentation:</strong> Training-time random flip (H/V), rotation (0.1), zoom (0.1), brightness (0.1).</li>
                <li><strong>Scenario 3 — CLAHE + Augmentation:</strong> LAB L-channel CLAHE (clip 2.0, 8×8 grid) plus training augmentation.</li>
              </ul>
              <p style="margin:0.6rem 0 0 0; font-size:0.84rem; color:#5C5347;">
                Training: Adam, SparseCategoricalCrossentropy, batch size 32, max 30 epochs,
                EarlyStopping (patience 5 monitoring <code>val_accuracy</code>).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    best_row = exp_df.loc[exp_df["experiment_id"] == cfg["experiment_id"]].iloc[0]
    st.markdown('<h2 class="bl-section-title">5. Model Selection & Reproducibility</h2>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="bl-plate-accent">
          <p style="margin:0; font-size:0.92rem; line-height:1.6;">
            Model selection relied strictly on <strong>validation performance</strong>
            (tie-break: validation loss, model order, scenario) — never on the holdout test set.
            <strong>MobileNetV2 (Scenario 1)</strong> achieved the highest validation accuracy
            (<strong>{best_row['validation_accuracy'] * 100:.2f}%</strong>, val loss
            <strong>{best_row['validation_loss']:.4f}</strong>, best epoch {int(best_row['best_epoch'])}),
            and its inference-only artifact (<code>proposed_model.keras</code>) was verified both
            locally on Windows and on Code Ocean Linux
            (<a href="https://codeocean.com/capsule/1551991/tree" target="_blank">capsule 1551991</a>).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
