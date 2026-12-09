"""
vision_ui.py
============
Streamlit page for "AI Vision Analysis". All AI logic lives in vision_analyzer.py;
this module only draws the interface. No Pandas / st.dataframe is used.

render_vision_page(grades, render_material_analysis)
    grades                    - list of grade names from the Excel database
    render_material_analysis  - app.py function that draws the existing database
                                analysis for one grade (reused, not duplicated)
"""

import hashlib
from html import escape

import streamlit as st

import vision_analyzer as va

GREEN = "#198754"


# ----------------------------- small HTML helpers -----------------------------

def _card(label, value):
    """White card with a green left border (matches the existing dashboard)."""
    if value in (None, "", []):
        return
    st.markdown(
        f"<div style='padding:8px 12px;margin:5px 0;background:#fff;"
        f"border-left:3px solid {GREEN};border-radius:4px;color:#26352c;'>"
        f"<b>{escape(str(label))}:</b> {escape(str(value))}</div>",
        unsafe_allow_html=True)


def _bullets(items):
    for item in items or []:
        st.markdown(f"- {item}")  # plain markdown (no raw HTML from the model)


def _badge(text, color=GREEN):
    st.markdown(
        f"<span style='background:{color};color:#fff;padding:5px 14px;"
        f"border-radius:14px;font-weight:600;'>{escape(str(text))}</span>",
        unsafe_allow_html=True)


def _privacy_notice(status):
    if status["local"]:
        st.info(
            "🔒 **Privacy:** the image is analysed by a model running on **your own computer** "
            "(Ollama). It is not sent to any online service and is not saved to disk."
        )
    else:
        st.info(
            "🔒 **Privacy:** the uploaded image is sent to the configured AI provider "
            "(Anthropic) for analysis. This app keeps it in memory only and does not save it "
            "to disk. Do not upload confidential or proprietary images."
        )


def _error(result):
    st.error(result["error"])
    if result.get("error_type") in ("missing_key", "connection", "model"):
        st.caption("Free option: install Ollama (https://ollama.com), then run  "
                   f"ollama pull {va._ollama_model()}  and retry. See the setup guide.")


# ----------------------------- shared upload block -----------------------------

def _upload_and_preview(mode_key):
    """File uploader + preview. Returns (uploaded_file or None, image_id)."""
    uploaded = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG or WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"upload_{mode_key}",
    )
    if uploaded is None:
        return None, None

    try:
        img = va.load_image(uploaded)
    except va.ImageValidationError as exc:
        st.error(str(exc))
        return None, None

    st.image(img, caption=f"{uploaded.name} ({img.size[0]}×{img.size[1]} px)")
    # A short hash identifies "this image" so old results are cleared when it changes.
    image_id = hashlib.sha256(uploaded.getvalue()).hexdigest()[:16]
    return uploaded, image_id


def _reset_if_new_image(mode_key, image_id):
    if st.session_state.get(f"{mode_key}_image_id") != image_id:
        st.session_state[f"{mode_key}_image_id"] = image_id
        st.session_state.pop(f"{mode_key}_result", None)
        st.session_state.pop(f"{mode_key}_linked_grade", None)


# ----------------------------- database link block -----------------------------

def _database_link(mode_key, grades, render_material_analysis,
                   category=None):
    """Let the user MANUALLY choose a grade; never auto-assigned from a photo."""
    st.divider()
    st.subheader("Connect to the material database")

    if category and category not in va.STEEL_CATEGORIES:
        st.info(
            f"The database currently contains steel grades only. The predicted category "
            f"('{category}') is not covered, so no grade can be linked."
        )
        return

    st.warning(
        "The AI cannot determine an exact grade from an image. Select a grade only if you "
        "know it from documentation, markings, a mill certificate or laboratory analysis."
    )
    if not grades:
        st.error("The steel grade database could not be loaded.")
        return

    confirmed = st.checkbox(
        "I confirm that I want to link this image to a grade chosen by me",
        key=f"{mode_key}_confirm")
    chosen = st.selectbox("Choose a steel grade from the database", options=grades,
                          key=f"{mode_key}_grade_select", disabled=not confirmed)
    if st.button("Show database analysis for this grade", key=f"{mode_key}_link_btn",
                 disabled=not confirmed):
        st.session_state[f"{mode_key}_linked_grade"] = chosen

    linked = st.session_state.get(f"{mode_key}_linked_grade")
    if confirmed and linked:
        st.success(f"Showing database information for **{linked}** "
                   "(user-selected, not identified by the AI).")
        render_material_analysis(linked)


# ----------------------------- Module A: material -----------------------------

def _show_material_result(result, grades, render_material_analysis):
    data = result["data"]
    for w in result.get("warnings", []):
        st.warning(w)
    if not data.get("image_usable", True):
        st.warning("The model judged this image unsuitable: " + data.get("image_quality_note", ""))

    st.header("Analysis results")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("**Predicted material category (AI prediction, not a measurement)**")
        _badge(data.get("likely_category", "Unknown"))
    with c2:
        st.metric("Visual confidence", str(data.get("category_confidence", "low")).title())

    alts = [a for a in data.get("alternative_categories", []) if a != data.get("likely_category")]
    if alts:
        st.caption("Other categories that cannot be excluded: " + ", ".join(alts))
    fam = data.get("candidate_material_families") or []
    if fam:
        st.caption("Possible material families (hypotheses only): " + "; ".join(fam))

    st.subheader("Visible physical characteristics")
    vc = data.get("visible_characteristics", {})
    for label, key in [("Surface appearance", "surface_appearance"), ("Texture", "texture"),
                       ("Visible corrosion", "visible_corrosion"),
                       ("Surface defects", "surface_defects"),
                       ("Visible coating", "visible_coating"),
                       ("Shape and product form", "shape_and_product_form")]:
        _card(label, vc.get(key))

    st.subheader("Possible applications")
    _bullets(data.get("possible_applications"))

    with st.expander("Why this category was suggested", expanded=False):
        st.write(data.get("category_reasoning", ""))
    with st.expander("Observed facts vs AI predictions vs what needs testing", expanded=False):
        st.markdown("**Directly observed in the image**")
        _bullets(data.get("directly_observed"))
        st.markdown("**AI-based predictions**")
        _bullets(data.get("model_predictions"))
        st.markdown("**Requires laboratory testing or documentation**")
        _bullets(data.get("requires_laboratory_or_documentation"))
    with st.expander("Limitations of visual identification", expanded=True):
        _bullets(data.get("limitations"))
        st.caption("A photograph cannot establish chemical composition or an exact steel "
                   "grade (e.g. AISI 4140).")
    st.caption(f"Model: {result.get('model', '')}")

    _database_link("mat", grades, render_material_analysis,
                   category=data.get("likely_category"))


def _material_mode(grades, render_material_analysis):
    st.write("Upload a photograph of a material or manufactured product to receive a "
             "cautious visual assessment.")
    uploaded, image_id = _upload_and_preview("mat")
    if uploaded is None:
        return
    _reset_if_new_image("mat", image_id)

    if st.button("🔍 Analyze Image", type="primary", key="mat_analyze"):
        with st.spinner("Analyzing image with the AI vision model…"):
            st.session_state["mat_result"] = va.analyze_material_image(uploaded)
        st.session_state.pop("mat_linked_grade", None)

    result = st.session_state.get("mat_result")
    if result:
        if result["ok"]:
            _show_material_result(result, grades, render_material_analysis)
        else:
            _error(result)


# ----------------------------- Module B: microstructure -----------------------------

def _show_micro_result(result, grades, render_material_analysis):
    data = result["data"]
    for w in result.get("warnings", []):
        st.warning(w)
    if not data.get("image_usable", True):
        st.warning("The model judged this image unsuitable for microstructure analysis.")

    st.header("Microstructure analysis results")
    c1, c2 = st.columns(2)
    c1.metric("Detected image type", str(data.get("image_type", "unclear")))
    q = data.get("image_quality", {})
    c2.metric("Scale bar visible", str(q.get("scale_bar_visible", "unclear")).title())

    st.subheader("1. Image observations")
    _bullets(data.get("observations"))
    _card("Focus and contrast", q.get("focus_and_contrast"))
    _card("Preparation artefacts", q.get("preparation_artifacts"))

    st.subheader("2. Possible microstructural features")
    for f in data.get("features", []):
        _card(f"{f.get('feature', '').title()} — {f.get('visibility', '')}", f.get("description"))
    if data.get("general_characteristics"):
        _card("General characteristics", data["general_characteristics"])

    st.subheader("3. Possible interpretations")
    st.caption("Possibilities, not confirmed identifications.")
    for item in data.get("possible_interpretations", []):
        with st.expander(f"{item.get('interpretation', '')}  (confidence: {item.get('confidence', 'low')})"):
            _card("Basis", item.get("basis"))
            _card("Alternative explanations", item.get("alternative_explanations"))

    with st.expander("4. Limitations", expanded=True):
        _bullets(data.get("limitations"))
        st.caption("No grain size, phase fraction or other quantitative measurement is reported.")
    with st.expander("5. Additional information required for reliable identification", expanded=True):
        _bullets(data.get("additional_information_needed"))

    meta = {k: v for k, v in data.get("user_metadata", {}).items() if v}
    if meta:
        with st.expander("Details you supplied (unverified)"):
            for k, v in meta.items():
                _card(k.replace("_", " ").title(), v)
    st.caption(f"Model: {result.get('model', '')}")

    _database_link("mic", grades, render_material_analysis)


def _micro_mode(grades, render_material_analysis):
    st.write("Upload a metallographic or microscopic image for a cautious, "
             "non-quantitative interpretation.")
    with st.expander("Optional details (improve the reliability of the interpretation)",
                     expanded=True):
        a, b = st.columns(2)
        meta = {
            "material_grade": a.text_input("Material grade", key="mic_grade_txt", max_chars=100),
            "magnification": b.text_input("Magnification (e.g. 500x)", key="mic_mag", max_chars=50),
            "etchant": a.text_input("Etchant (e.g. 2% nital)", key="mic_etch", max_chars=100),
            "heat_treatment": b.text_input("Heat-treatment condition", key="mic_ht", max_chars=100),
            "scale_bar": a.text_input("Scale-bar information", key="mic_scale", max_chars=100),
        }
    uploaded, image_id = _upload_and_preview("mic")
    if uploaded is None:
        return
    _reset_if_new_image("mic", image_id)

    if st.button("🔍 Analyze Image", type="primary", key="mic_analyze"):
        with st.spinner("Analyzing microstructure with the AI vision model…"):
            st.session_state["mic_result"] = va.analyze_microstructure_image(uploaded, meta)
        st.session_state.pop("mic_linked_grade", None)

    result = st.session_state.get("mic_result")
    if result:
        if result["ok"]:
            _show_micro_result(result, grades, render_material_analysis)
        else:
            _error(result)


# ----------------------------- page entry point -----------------------------

def render_vision_page(grades, render_material_analysis):
    st.header("AI Vision Analysis")
    st.write("AI-assisted visual screening of materials and microstructures. Results are "
             "predictions to support - never replace - documentation and laboratory testing.")

    status = va.get_provider_status()
    if status["ready"]:
        st.success(f"{status['label']} — model: {status['model']}. {status['detail']}")
    else:
        st.warning(f"{status['label']}: {status['detail']} You can still upload and preview "
                   "images; analysis starts working once this is resolved.")
    _privacy_notice(status)

    mode = st.radio("Analysis mode", ["Material Recognition", "Microstructure Analysis"],
                    horizontal=True, key="vision_mode")
    st.divider()
    if mode == "Material Recognition":
        _material_mode(grades, render_material_analysis)
    else:
        _micro_mode(grades, render_material_analysis)