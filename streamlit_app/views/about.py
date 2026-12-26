"""About page detailing research metadata, team, links, limitations, and status."""

from __future__ import annotations

import streamlit as st


def render(artifacts: dict, bundle: dict) -> None:
    st.markdown(
        """
        <div class="bl-kicker">Project Information</div>
        <h1 class="bl-title">About BatikLens</h1>
        <p class="bl-subtitle">
          Research attribution, institutional affiliation, reproducibility links,
          dataset provenance, and known limitations.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="bl-rule">', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="bl-plate">
          <div class="bl-stat-label">Research Title</div>
          <p style="font-family:Georgia, serif; font-size:1.18rem; margin:0.25rem 0 0.9rem 0;">
            Batik Keraton Motif Classification Using Convolutional Neural Networks and
            Transfer Learning with Data Augmentation
          </p>
          <div class="bl-stat-label">Institution</div>
          <p style="margin:0.25rem 0 0 0; font-size:0.94rem;">
            Department of Informatics, <strong>Universitas Muhammadiyah Malang</strong>, Indonesia
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_team, col_links = st.columns(2, gap="large")
    with col_team:
        st.markdown(
            """
            <div class="bl-plate">
              <div class="bl-stat-label">Authors & Research Team</div>
              <ul style="margin:0.4rem 0 0 1.1rem; font-size:0.93rem; line-height:1.7;">
                <li><strong>Agus Eko Minarno</strong> (Supervisor — <code>aguseko@umm.ac.id</code>)</li>
                <li><strong>Maullana Ilham Ar Rosyiid Mariandi</strong></li>
                <li><strong>Muhammad Dai Takdir</strong></li>
                <li><strong>Muhammad Saleh Arief Wibowo</strong></li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_links:
        st.markdown(
            """
            <div class="bl-plate">
              <div class="bl-stat-label">Research Resources</div>
              <ul style="margin:0.4rem 0 0 1.1rem; font-size:0.93rem; line-height:1.7;">
                <li><strong>Dataset:</strong> <a href="https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton" target="_blank">Kaggle — Dataset Batik Keraton (v1)</a></li>
                <li><strong>Code Ocean Capsule:</strong> <a href="https://codeocean.com/capsule/1551991/tree" target="_blank">capsule/1551991</a></li>
                <li><strong>Publication / DOI Status:</strong> Pending official verification (no DOI claimed)</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<h2 class="bl-section-title">Model Integrity Verification</h2>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="bl-plate-accent">
          <p style="margin:0; font-size:0.88rem; line-height:1.65;">
            <strong>Bundled model:</strong> <code>models/proposed_model.keras</code><br>
            <strong>SHA-256:</strong> <span class="bl-mono">{bundle['model_sha256']}</span><br>
            <strong>Parameters:</strong> {bundle['parameters_total']:,} total
            ({bundle['parameters_trainable']:,} trainable / {bundle['parameters_non_trainable']:,} non-trainable)<br>
            <strong>Internal normalization:</strong> <code>{bundle['normalization']['layer_name']}</code>
            (scale = 1/127.5, offset = −1.0)
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<h2 class="bl-section-title">Research & Deployment Limitations</h2>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Closed four-class scope:** The model only classifies *Kawung*, *Mega Mendung*, *Parang*, and *Truntum*. It does not include out-of-distribution rejection, so unrelated images still receive one of the four labels.
        - **Single curated dataset:** Generalization to unseen batik regions, lighting conditions, folds, or mobile camera perspectives may differ from holdout testing accuracy (90.91%).
        - **Single holdout seed & similarity groups:** The 80/10/10 holdout split uses a single random seed (`42`), and pHash grouping may contain occasional false positives or undetected near-duplicates.
        - **Dataset licensing:** Redistribution permissions for the third-party Kaggle dataset have not been independently verified for public republication; therefore BatikLens intentionally does **not** bundle the full dataset or third-party sample photographs.
        - **Publication status:** Code Ocean capsule publication and DOI assignment remain pending until officially verified.
        """
    )
