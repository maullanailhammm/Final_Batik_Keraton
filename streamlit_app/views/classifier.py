"""Interactive Classifier page for BatikLens."""

from __future__ import annotations

import streamlit as st

from utils.inference import PredictionResult, predict_from_bytes
from utils.motif_info import MOTIF_INFO, MOTIF_SVGS
from utils.preprocessing import (
    MAX_UPLOAD_BYTES,
    ImageValidationError,
    validate_upload_bytes,
)
from utils.visualization import plot_probability_distribution


def _clear_classifier_state() -> None:
    st.session_state["last_prediction"] = None
    st.session_state["last_preview_rgb"] = None
    st.session_state["last_upload_name"] = None
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1


def render(artifacts: dict, bundle: dict) -> None:
    st.markdown(
        """
        <div class="bl-kicker">Interactive Inference · CPU Deployment</div>
        <h1 class="bl-title">Batik Motif Classifier</h1>
        <p class="bl-subtitle">
          Upload a JPG, JPEG, or PNG textile photograph to run live inference with the
          validated <strong>MobileNetV2 (Scenario 1)</strong> model. Uploaded images are
          processed strictly in memory and are never saved permanently.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0

    left, right = st.columns([1.0, 1.15], gap="large")

    with left:
        st.markdown('<h2 class="bl-section-title" style="margin-top:0.2rem;">1. Upload Image</h2>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            f"Choose a batik image (JPG, JPEG, PNG · max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            key=f"batik_uploader_{st.session_state['uploader_nonce']}",
        )

        raw_bytes: bytes | None = None
        valid_upload = False
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            if st.session_state.get("last_upload_name") != uploaded.name:
                st.session_state["last_prediction"] = None
                st.session_state["last_preview_rgb"] = None
                st.session_state["last_upload_name"] = uploaded.name

            try:
                w, h = validate_upload_bytes(raw_bytes, filename=uploaded.name)
                valid_upload = True
                st.image(
                    raw_bytes,
                    caption=f"{uploaded.name} · {w} × {h} px · {len(raw_bytes) / 1024:.1f} KB",
                    width="stretch",
                )
            except ImageValidationError as exc:
                st.error(f"Invalid image: {exc}")

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            classify_clicked = st.button(
                "Classify Motif",
                type="primary",
                disabled=not valid_upload,
                width="stretch",
            )
        with btn_col2:
            if st.button("Reset", type="secondary", width="stretch"):
                _clear_classifier_state()
                st.rerun()

        if classify_clicked and raw_bytes is not None and uploaded is not None:
            with st.spinner("Running preprocessing and MobileNetV2 inference..."):
                try:
                    result, rgb_preview = predict_from_bytes(
                        bundle=bundle,
                        raw_bytes=raw_bytes,
                        filename=uploaded.name,
                    )
                    st.session_state["last_prediction"] = result
                    st.session_state["last_preview_rgb"] = rgb_preview
                except ImageValidationError as exc:
                    st.error(f"Image validation failed: {exc}")
                except Exception as exc:
                    st.error(f"Inference failed: {type(exc).__name__}: {exc}")

        with st.expander("Preprocessing pipeline applied"):
            st.markdown(
                """
                - Color decoding via **OpenCV** (`IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION`) → **RGB**
                - Resize to **224 × 224** using `cv2.INTER_AREA`
                - Cast to **`float32`**, value range preserved in **`[0, 255]`**
                - **No** CLAHE, **no** data augmentation, **no** external `/ 255` or `preprocess_input`
                - Normalization handled **internally** by the model's `rescale_minus1_1` layer
                """
            )

    with right:
        st.markdown('<h2 class="bl-section-title" style="margin-top:0.2rem;">2. Prediction Result</h2>', unsafe_allow_html=True)
        result: PredictionResult | None = st.session_state.get("last_prediction")

        if result is None:
            st.markdown(
                """
                <div class="bl-plate">
                  <div class="bl-stat-label">Awaiting Input</div>
                  <p style="margin:0.4rem 0 0 0; color:#5C5347; font-size:0.93rem;">
                    Upload a valid batik image on the left and click <strong>Classify Motif</strong>
                    to inspect the predicted motif, confidence score, and full probability
                    distribution across all four supported classes.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            info = MOTIF_INFO[result.predicted_label]
            st.markdown(
                f"""
                <div class="bl-result-box">
                  <div class="bl-stat-label">Predicted Motif (Class ID {result.predicted_id})</div>
                  <div class="bl-result-class">{result.predicted_label}</div>
                  <p class="bl-result-meta">
                    Softmax confidence: <strong>{result.confidence * 100:.2f}%</strong>
                    &nbsp;·&nbsp; Inference time: <strong>{result.inference_ms:.1f} ms</strong>
                    &nbsp;·&nbsp; Input: {result.original_width} × {result.original_height} px
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig = plot_probability_distribution(
                result.probabilities, result.predicted_label
            )
            st.plotly_chart(fig, width="stretch")

            prob_rows = [
                {
                    "Class ID": bundle["class_mapping"][lbl],
                    "Motif": lbl,
                    "Probability (%)": round(prob * 100.0, 4),
                }
                for lbl, prob in sorted(
                    result.probabilities.items(), key=lambda kv: kv[1], reverse=True
                )
            ]
            st.dataframe(prob_rows, width="stretch", hide_index=True)

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "Download JSON",
                    data=result.to_json(),
                    file_name=f"batiklens_prediction_{result.predicted_label.lower().replace(' ', '_')}.json",
                    mime="application/json",
                    width="stretch",
                )
            with dl_col2:
                st.download_button(
                    "Download CSV",
                    data=result.to_csv(),
                    file_name=f"batiklens_prediction_{result.predicted_label.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.markdown(
                f"""
                <div class="bl-plate-accent" style="margin-top:1rem;">
                  <div class="bl-stat-label">Cultural Context — {result.predicted_label}</div>
                  <p style="margin:0.25rem 0 0.35rem 0; font-size:0.86rem; color:#6B4423;">
                    <strong>Origin:</strong> {info['origin']}
                  </p>
                  <p style="margin:0; font-size:0.9rem; line-height:1.55; color:#231F1A;">
                    {info['cultural_context']}
                  </p>
                </div>
                <div class="bl-svg-frame" style="max-width:260px;">
                  {MOTIF_SVGS[result.predicted_label]}
                </div>
                <div class="bl-caption">Schematic motif illustration for visual reference (not a dataset image).</div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="bl-notice">
          <strong>Important Scope Limitation:</strong> This classifier recognizes only four
          classes (<em>Kawung</em>, <em>Mega Mendung</em>, <em>Parang</em>, and <em>Truntum</em>).
          Out-of-distribution inputs—such as photographs of other batik motifs or non-batik
          objects—will still receive a prediction among these four labels. Treat the softmax
          confidence as a relative model score rather than a guarantee of accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )
