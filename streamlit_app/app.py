"""BatikLens — Intelligent Batik Motif Classification.

Entry point for the Streamlit application. Run from the project root with:
    .venv-deploy/Scripts/python.exe -m streamlit run streamlit_app/app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from utils.inference import load_model_bundle, load_research_artifacts
from views import about, batik_explorer, classifier, home, methodology, model_performance

APP_ROOT = Path(__file__).resolve().parent
STYLES_PATH = APP_ROOT / "assets" / "styles.css"

PAGES = {
    "Home": home.render,
    "Classifier": classifier.render,
    "Batik Explorer": batik_explorer.render,
    "Model Performance": model_performance.render,
    "Research Methodology": methodology.render,
    "About": about.render,
}


@st.cache_resource(show_spinner="Loading MobileNetV2 model...")
def get_model_bundle() -> dict:
    return load_model_bundle()


@st.cache_data(show_spinner=False)
def get_research_artifacts() -> dict:
    return load_research_artifacts()


def inject_styles() -> None:
    if STYLES_PATH.is_file():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="BatikLens — Batik Keraton Motif Classification",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    try:
        bundle = get_model_bundle()
        artifacts = get_research_artifacts()
    except Exception as exc:
        st.error(
            f"Application initialization failed while loading model or research artifacts: "
            f"{type(exc).__name__}: {exc}"
        )
        st.stop()

    page_names = list(PAGES.keys())
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in page_names:
        st.session_state["nav_page"] = "Home"

    # Apply any pending programmatic navigation (e.g., Home CTA buttons)
    # BEFORE the sidebar radio widget instantiates so its keyed state stays in sync.
    pending_page = st.session_state.pop("pending_nav_page", None)
    if pending_page in page_names:
        st.session_state["nav_page"] = pending_page
        st.session_state["nav_radio"] = pending_page

    if "nav_radio" not in st.session_state or st.session_state["nav_radio"] not in page_names:
        st.session_state["nav_radio"] = st.session_state["nav_page"]

    with st.sidebar:
        st.markdown(
            """
            <div class="bl-brand">
              <div class="bl-brand-title">BatikLens</div>
              <div class="bl-brand-sub">Batik Keraton Research</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Navigation",
            options=page_names,
            key="nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown(
            f"""
            <div class="bl-sidebar-note">
              <strong>Model:</strong> {bundle['config']['model']} (S{bundle['config']['scenario']})<br>
              <strong>Classes:</strong> {len(bundle['classes'])} motifs<br>
              <strong>Inference:</strong> CPU · float32 [0, 255]<br>
              <strong>Status:</strong> Local validation build<br>
              <span style="display:block; margin-top:0.5rem;">
                Universitas Muhammadiyah Malang
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    PAGES[st.session_state["nav_page"]](artifacts, bundle)

    st.markdown(
        """
        <div class="bl-footer">
          BatikLens — Research platform for <em>Batik Keraton Motif Classification Using
          Convolutional Neural Networks and Transfer Learning with Data Augmentation</em>.
          Universitas Muhammadiyah Malang.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
