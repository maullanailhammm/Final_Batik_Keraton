"""Batik Explorer educational page with verified cultural information and citations."""

from __future__ import annotations

import streamlit as st

from utils.motif_info import CULTURAL_REFERENCES, MOTIF_INFO, MOTIF_SVGS


def render(artifacts: dict, bundle: dict) -> None:
    st.markdown(
        """
        <div class="bl-kicker">Cultural Heritage Reference</div>
        <h1 class="bl-title">Batik Explorer</h1>
        <p class="bl-subtitle">
          Historical origins, visual grammar, and symbolic philosophy behind the four
          Indonesian batik motifs studied in this research. Visual diagrams below are
          original minimalist vector schematics created for educational use rather than
          photographs from third-party datasets.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="bl-rule">', unsafe_allow_html=True)

    for label in bundle["classes"]:
        info = MOTIF_INFO[label]
        cid = bundle["class_mapping"][label]
        col_art, col_txt = st.columns([1.0, 2.0], gap="large")
        with col_art:
            st.markdown(
                f"""
                <div class="bl-svg-frame">{MOTIF_SVGS[label]}</div>
                <div class="bl-caption">
                  Schematic geometric illustration of <strong>{label}</strong> (class ID {cid}).
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_txt:
            features_html = "".join(f"<li>{item}</li>" for item in info["visual_features"])
            st.markdown(
                f"""
                <div class="bl-plate">
                  <div class="bl-motif-origin">{info['origin']} · {info['category']}</div>
                  <h2 style="margin:0.1rem 0 0.5rem 0; font-size:1.45rem;">{label}</h2>
                  <p style="margin:0 0 0.6rem 0; font-size:0.93rem; line-height:1.58;">
                    {info['summary']}
                  </p>
                  <p style="margin:0 0 0.45rem 0; font-size:0.91rem; line-height:1.58; color:#4A4238;">
                    {info['cultural_context']}
                  </p>
                  <p style="margin:0.4rem 0 0.25rem 0; font-size:0.82rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:#6B4423;">
                    Key Visual Characteristics
                  </p>
                  <ul style="margin:0 0 0.5rem 1.15rem; font-size:0.89rem; color:#4A4238; line-height:1.5;">
                    {features_html}
                  </ul>
                  <p style="margin:0; font-size:0.86rem; color:#5C5347;">
                    <strong>Traditional context:</strong> {info['traditional_use']}
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<h2 class="bl-section-title">Cultural & Institutional References</h2>', unsafe_allow_html=True)
    for ref in CULTURAL_REFERENCES:
        st.markdown(f"- [{ref['title']}]({ref['url']}) — {ref['note']}")
