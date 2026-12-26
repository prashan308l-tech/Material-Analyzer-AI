"""
vision_ui.py
============
Streamlit UI for AI Vision Analysis.
Gemini-powered material recognition and microstructure analysis.
No Pandas / st.dataframe is used.
"""

import hashlib
import time
from html import escape

import streamlit as st
import vision_analyzer as va

GREEN = "#198754"

# Each image analysis call hits the Gemini API (billed to GEMINI_API_KEY).
# This caps calls per browser session so a publicly deployed instance
# can't be used to run up API cost/quota by repeated uploads.
_RATE_LIMIT_MAX_CALLS = 20
_RATE_LIMIT_WINDOW_SECONDS = 600  # 10 minutes


def _rate_limit_ok(action_key: str) -> bool:

    history_key = f"_rate_{action_key}"

    now = time.time()

    timestamps = [
        t for t in st.session_state.get(history_key, [])
        if now - t < _RATE_LIMIT_WINDOW_SECONDS
    ]

    if len(timestamps) >= _RATE_LIMIT_MAX_CALLS:

        st.error(
            f"Rate limit reached ({_RATE_LIMIT_MAX_CALLS} AI requests per "
            f"{_RATE_LIMIT_WINDOW_SECONDS // 60} minutes for this session). "
            "Please wait a few minutes and try again."
        )

        return False

    timestamps.append(now)
    st.session_state[history_key] = timestamps

    return True


# ----------------------------- HTML helpers -----------------------------

def _card(label, value):
    """White card with a green left border."""
    if value in (None, "", []):
        return

    st.markdown(
        f"<div style='padding:8px 12px;margin:5px 0;background:#fff;"
        f"border-left:3px solid {GREEN};border-radius:4px;color:#26352c;'>"
        f"<b>{escape(str(label))}:</b> {escape(str(value))}</div>",
        unsafe_allow_html=True
    )


def _bullets(items):
    for item in items or []:
        st.markdown(f"- {item}")


def _badge(text, color=GREEN):
    st.markdown(
        f"<span style='background:{color};color:#fff;padding:5px 14px;"
        f"border-radius:14px;font-weight:600;'>{escape(str(text))}</span>",
        unsafe_allow_html=True
    )


# ----------------------------- Gemini status -----------------------------

def _privacy_notice(status):
    st.info(
        "🔒 **Privacy:** The uploaded image is sent to Google Gemini "
        "for AI analysis. The application processes the image in memory "
        "and does not intentionally save it to disk. Do not upload "
        "confidential or proprietary images."
    )


def _error(result):
    error_message = result.get("error", "An unexpected error occurred.")
    error_type = result.get("error_type", "")

    st.error(error_message)

    if error_type == "missing_key":
        st.warning(
            "Gemini API key is missing. Add GEMINI_API_KEY to your "
            "Streamlit secrets."
        )

    elif error_type == "connection":
        st.info(
            "Check your internet connection and try again."
        )

    elif error_type == "model":
        st.info(
            "The configured Gemini model may be unavailable or may not "
            "support image input. Check the model configuration in "
            "vision_analyzer.py."
        )

    elif error_type == "rate_limit":
        st.info(
            "The Gemini API request limit may have been reached. "
            "Wait a little and try again."
        )


# ----------------------------- Image upload -----------------------------

def _upload_and_preview(mode_key):
    """Upload image and display preview."""

    uploaded = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"upload_{mode_key}"
    )

    if uploaded is None:
        return None, None

    try:
        img = va.load_image(uploaded)

    except va.ImageValidationError as exc:
        st.error(str(exc))
        return None, None

    st.image(
        img,
        caption=f"{uploaded.name} ({img.size[0]} × {img.size[1]} px)"
    )

    image_id = hashlib.sha256(
        uploaded.getvalue()
    ).hexdigest()[:16]

    return uploaded, image_id


def _reset_if_new_image(mode_key, image_id):
    """Clear previous results when a different image is uploaded."""

    if st.session_state.get(f"{mode_key}_image_id") != image_id:

        st.session_state[f"{mode_key}_image_id"] = image_id

        st.session_state.pop(f"{mode_key}_result", None)
        st.session_state.pop(f"{mode_key}_linked_grade", None)


# ----------------------------- Database link -----------------------------

def _database_link(
    mode_key,
    grades,
    render_material_analysis,
    category=None
):
    """Allow manual grade selection. Never identify exact grade from image."""

    st.divider()
    st.subheader("Connect to the material database")

    if category and category not in va.STEEL_CATEGORIES:
        st.info(
            f"The database currently contains steel grades only. "
            f"The predicted category '{category}' is not covered."
        )
        return

    st.warning(
        "AI cannot determine an exact steel grade from a photograph. "
        "Select a grade only if you know it from documentation, markings, "
        "a mill certificate or laboratory analysis."
    )

    if not grades:
        st.error("The steel grade database could not be loaded.")
        return

    confirmed = st.checkbox(
        "I confirm that I want to link this image to a grade chosen by me",
        key=f"{mode_key}_confirm"
    )

    chosen = st.selectbox(
        "Choose a steel grade from the database",
        options=grades,
        key=f"{mode_key}_grade_select",
        disabled=not confirmed
    )

    if st.button(
        "Show database analysis for this grade",
        key=f"{mode_key}_link_btn",
        disabled=not confirmed
    ):
        st.session_state[f"{mode_key}_linked_grade"] = chosen

    linked = st.session_state.get(f"{mode_key}_linked_grade")

    if confirmed and linked:
        st.success(
            f"Showing database information for **{linked}** "
            "(user-selected, not identified by AI)."
        )

        render_material_analysis(linked)


# ----------------------------- Material recognition -----------------------------

def _show_material_result(
    result,
    grades,
    render_material_analysis
):

    data = result["data"]

    for warning in result.get("warnings", []):
        st.warning(warning)

    if not data.get("image_usable", True):
        st.warning(
            "The model judged this image unsuitable: "
            + data.get("image_quality_note", "")
        )

    st.header("Analysis results")

    c1, c2 = st.columns([2, 1])

    with c1:
        st.markdown(
            "**Predicted material category "
            "(AI prediction, not a measurement)**"
        )
        _badge(data.get("likely_category", "Unknown"))

    with c2:
        st.metric(
            "Visual confidence",
            str(data.get("category_confidence", "low")).title()
        )

    alternatives = [
        a for a in data.get("alternative_categories", [])
        if a != data.get("likely_category")
    ]

    if alternatives:
        st.caption(
            "Other categories that cannot be excluded: "
            + ", ".join(alternatives)
        )

    families = data.get("candidate_material_families") or []

    if families:
        st.caption(
            "Possible material families (hypotheses only): "
            + "; ".join(families)
        )

    st.subheader("Visible physical characteristics")

    characteristics = data.get("visible_characteristics", {})

    fields = [
        ("Surface appearance", "surface_appearance"),
        ("Texture", "texture"),
        ("Visible corrosion", "visible_corrosion"),
        ("Surface defects", "surface_defects"),
        ("Visible coating", "visible_coating"),
        ("Shape and product form", "shape_and_product_form")
    ]

    for label, key in fields:
        _card(label, characteristics.get(key))

    st.subheader("Possible applications")
    _bullets(data.get("possible_applications"))

    with st.expander("Why this category was suggested"):
        st.write(data.get("category_reasoning", ""))

    with st.expander(
        "Observed facts vs AI predictions vs what needs testing"
    ):

        st.markdown("**Directly observed in the image**")
        _bullets(data.get("directly_observed"))

        st.markdown("**AI-based predictions**")
        _bullets(data.get("model_predictions"))

        st.markdown(
            "**Requires laboratory testing or documentation**"
        )
        _bullets(
            data.get("requires_laboratory_or_documentation")
        )

    with st.expander(
        "Limitations of visual identification",
        expanded=True
    ):
        _bullets(data.get("limitations"))

        st.caption(
            "A photograph cannot establish chemical composition "
            "or an exact steel grade (for example, AISI 4140)."
        )

    st.caption(f"Model: {result.get('model', '')}")

    _database_link(
        "mat",
        grades,
        render_material_analysis,
        category=data.get("likely_category")
    )


def _material_mode(grades, render_material_analysis):

    st.write(
        "Upload a photograph of a material or manufactured product "
        "to receive a cautious visual assessment."
    )

    uploaded, image_id = _upload_and_preview("mat")

    if uploaded is None:
        return

    _reset_if_new_image("mat", image_id)

    if st.button(
        "🔍 Analyze Image",
        type="primary",
        key="mat_analyze"
    ):

        if _rate_limit_ok("vision_material"):

            with st.spinner("Analyzing image with Gemini Vision..."):

                st.session_state["mat_result"] = (
                    va.analyze_material_image(uploaded)
                )

            st.session_state.pop("mat_linked_grade", None)

    result = st.session_state.get("mat_result")

    if result:

        if result.get("ok"):
            _show_material_result(
                result,
                grades,
                render_material_analysis
            )

        else:
            _error(result)


# ----------------------------- Microstructure analysis -----------------------------

def _show_micro_result(
    result,
    grades,
    render_material_analysis
):

    data = result["data"]

    for warning in result.get("warnings", []):
        st.warning(warning)

    if not data.get("image_usable", True):
        st.warning(
            "The model judged this image unsuitable "
            "for microstructure analysis."
        )

    st.header("Microstructure analysis results")

    c1, c2 = st.columns(2)

    c1.metric(
        "Detected image type",
        str(data.get("image_type", "unclear"))
    )

    quality = data.get("image_quality", {})

    c2.metric(
        "Scale bar visible",
        str(quality.get("scale_bar_visible", "unclear")).title()
    )

    st.subheader("1. Image observations")

    _bullets(data.get("observations"))

    _card(
        "Focus and contrast",
        quality.get("focus_and_contrast")
    )

    _card(
        "Preparation artefacts",
        quality.get("preparation_artifacts")
    )

    st.subheader("2. Possible microstructural features")

    for feature in data.get("features", []):

        _card(
            f"{feature.get('feature', '').title()} — "
            f"{feature.get('visibility', '')}",
            feature.get("description")
        )

    if data.get("general_characteristics"):
        _card(
            "General characteristics",
            data["general_characteristics"]
        )

    st.subheader("3. Possible interpretations")

    st.caption("Possibilities, not confirmed identifications.")

    for item in data.get("possible_interpretations", []):

        with st.expander(
            f"{item.get('interpretation', '')} "
            f"(confidence: {item.get('confidence', 'low')})"
        ):

            _card("Basis", item.get("basis"))

            _card(
                "Alternative explanations",
                item.get("alternative_explanations")
            )

    with st.expander("4. Limitations", expanded=True):

        _bullets(data.get("limitations"))

        st.caption(
            "No grain size, phase fraction or other quantitative "
            "measurement is reported."
        )

    with st.expander(
        "5. Additional information required for reliable identification",
        expanded=True
    ):

        _bullets(data.get("additional_information_needed"))

    metadata = {
        k: v for k, v in data.get("user_metadata", {}).items()
        if v
    }

    if metadata:

        with st.expander("Details you supplied (unverified)"):

            for key, value in metadata.items():

                _card(
                    key.replace("_", " ").title(),
                    value
                )

    st.caption(f"Model: {result.get('model', '')}")

    _database_link(
        "mic",
        grades,
        render_material_analysis
    )


def _micro_mode(grades, render_material_analysis):

    st.write(
        "Upload a metallographic or microscopic image for a cautious, "
        "non-quantitative interpretation."
    )

    with st.expander(
        "Optional details (improve the reliability of the interpretation)",
        expanded=True
    ):

        a, b = st.columns(2)

        metadata = {
            "material_grade": a.text_input(
                "Material grade",
                key="mic_grade_txt",
                max_chars=100
            ),

            "magnification": b.text_input(
                "Magnification (e.g. 500x)",
                key="mic_mag",
                max_chars=50
            ),

            "etchant": a.text_input(
                "Etchant (e.g. 2% nital)",
                key="mic_etch",
                max_chars=100
            ),

            "heat_treatment": b.text_input(
                "Heat-treatment condition",
                key="mic_ht",
                max_chars=100
            ),

            "scale_bar": a.text_input(
                "Scale-bar information",
                key="mic_scale",
                max_chars=100
            )
        }

    uploaded, image_id = _upload_and_preview("mic")

    if uploaded is None:
        return

    _reset_if_new_image("mic", image_id)

    if st.button(
        "🔍 Analyze Image",
        type="primary",
        key="mic_analyze"
    ):

        if _rate_limit_ok("vision_micro"):

            with st.spinner(
                "Analyzing microstructure with Gemini Vision..."
            ):

                st.session_state["mic_result"] = (
                    va.analyze_microstructure_image(
                        uploaded,
                        metadata
                    )
                )

            st.session_state.pop("mic_linked_grade", None)

    result = st.session_state.get("mic_result")

    if result:

        if result.get("ok"):

            _show_micro_result(
                result,
                grades,
                render_material_analysis
            )

        else:
            _error(result)


# ----------------------------- Main page -----------------------------

def render_vision_page(grades, render_material_analysis):

    st.header("AI Vision Analysis")

    st.write(
        "AI-assisted visual screening of materials and microstructures. "
        "Results are predictions to support — never replace — "
        "documentation and laboratory testing."
    )

    status = va.get_provider_status()

    if status.get("ready"):

        st.success(
            f"{status.get('label', 'Gemini')} — "
            f"model: {status.get('model', 'Not specified')}. "
            f"{status.get('detail', '')}"
        )

    else:

        st.warning(
            f"{status.get('label', 'Gemini unavailable')}: "
            f"{status.get('detail', '')} "
            "You can still upload and preview images; "
            "analysis starts working once this is resolved."
        )

    _privacy_notice(status)

    mode = st.radio(
        "Analysis mode",
        [
            "Material Recognition",
            "Microstructure Analysis"
        ],
        horizontal=True,
        key="vision_mode"
    )

    st.divider()

    if mode == "Material Recognition":

        _material_mode(
            grades,
            render_material_analysis
        )

    else:

        _micro_mode(
            grades,
            render_material_analysis
        )
