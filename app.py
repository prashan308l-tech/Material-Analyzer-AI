from __future__ import annotations

import sys
import csv
import io
from pathlib import Path
from html import escape
from datetime import datetime

import streamlit as st
from openpyxl import load_workbook

# ----------------------------- project paths -----------------------------

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
EXCEL_FILE = DATA_DIR / "steel_data.xlsx"

sys.path.insert(0, str(SRC_DIR))

import vision_ui
from agent import ask_materialai, check_ollama_status


# ----------------------------- page setup -----------------------------

st.set_page_config(
    page_title="MaterialAI | Carbon Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------- access control -----------------------------
#
# Every AI page in this app (AI Material Assistant, AI Vision) calls the
# Gemini API using YOUR GEMINI_API_KEY. Without a gate here, anyone who
# finds a publicly deployed URL for this app can use your key and run up
# your quota / bill. Set APP_PASSWORD in .streamlit/secrets.toml (or the
# Streamlit Cloud "Secrets" settings) to require a password before the
# app loads. If APP_PASSWORD is not set, the app behaves exactly as
# before (no gate) -- this is meant for when you deploy it publicly.

def _require_access():

    app_password = st.secrets.get("APP_PASSWORD", "")

    if not app_password:
        # No password configured -> access control is off.
        return

    if st.session_state.get("_authed"):
        return

    st.title("🌿 MaterialAI")
    st.caption("This dashboard is password-protected.")

    entered = st.text_input(
        "Enter access password",
        type="password",
        key="_password_input"
    )

    if st.button("Unlock", type="primary"):

        if entered == app_password:
            st.session_state["_authed"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    st.stop()


_require_access()


# ----------------------------- rate limiting -----------------------------
#
# The AI Material Assistant and AI Vision pages each make a Gemini API
# call (billed to GEMINI_API_KEY). This caps how many such calls a single
# browser session can make per rolling time window, to limit abuse/cost
# if the app is exposed publicly. Local/offline use is unaffected unless
# the cap is actually hit.

import time as _time

_RATE_LIMIT_MAX_CALLS = 20
_RATE_LIMIT_WINDOW_SECONDS = 600  # 10 minutes


def _check_rate_limit(action_key: str) -> bool:
    """Returns True if the action is allowed; shows an error and returns
    False if the session has exceeded the limit for this action."""

    history_key = f"_rate_{action_key}"

    now = _time.time()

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


GREEN = "#168653"
DARK = "#18352A"
MUTED = "#687B70"
PALE = "#EAF5EE"
BORDER = "#DCE9E0"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
    }}

    .stApp {{
        background: #F6F9F7;
        color: {DARK};
    }}

    [data-testid="stAppViewContainer"] {{
        background: #F6F9F7;
    }}

    [data-testid="stSidebar"] {{
        background: #EDF5EF;
        border-right: 1px solid {BORDER};
    }}

    [data-testid="stSidebar"] * {{
        color: {DARK};
    }}

    h1, h2, h3 {{
        color: {DARK} !important;
        letter-spacing: -0.025em;
    }}

    .block-container {{
        padding-top: 1.7rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }}

    [data-testid="stMetric"] {{
        background: white;
        border: 1px solid {BORDER};
        padding: 16px 18px;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(24,53,42,.035);
    }}

    [data-testid="stMetricLabel"] {{
        color: {MUTED} !important;
        font-weight: 600;
    }}

    [data-testid="stMetricValue"] {{
        color: {GREEN} !important;
        font-weight: 700;
    }}

    .hero {{
        background: linear-gradient(115deg,#E8F5EC 0%,#FFFFFF 75%);
        border: 1px solid {BORDER};
        border-radius: 18px;
        padding: 25px 28px;
        margin-bottom: 18px;
    }}

    .hero-kicker {{
        color: {GREEN};
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }}

    .hero-title {{
        color: {DARK};
        font-size: 31px;
        font-weight: 700;
        margin: 5px 0 4px;
    }}

    .hero-sub {{
        color: {MUTED};
        font-size: 14px;
        margin: 0;
    }}

    .section-note {{
        color: {MUTED};
        font-size: 13px;
        margin-top: -7px;
    }}

    .data-card {{
        background: white;
        border: 1px solid {BORDER};
        border-radius: 13px;
        padding: 14px 16px;
        margin: 7px 0;
    }}

    .data-card b {{
        color: {DARK};
    }}

    .tag {{
        display:inline-block;
        background:{PALE};
        color:{GREEN};
        padding:4px 10px;
        border-radius:20px;
        font-size:11px;
        font-weight:700;
    }}

    .stButton > button[kind="primary"] {{
        background:{GREEN};
        border:1px solid {GREEN};
        border-radius:9px;
        color:white;
        font-weight:600;
    }}

    .stButton > button[kind="primary"]:hover {{
        background:#116D43;
        border-color:#116D43;
        color:white;
    }}

    .stDownloadButton > button {{
        border-radius:9px;
    }}

    hr {{
        border-color: {BORDER};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- data access -----------------------------

@st.cache_data(show_spinner=False)
def read_sheet(sheet_name: str) -> list[dict]:

    if not EXCEL_FILE.exists():
        raise FileNotFoundError(
            f"Database file not found: {EXCEL_FILE}"
        )

    wb = load_workbook(
        EXCEL_FILE,
        read_only=True,
        data_only=True
    )

    try:

        if sheet_name not in wb.sheetnames:
            raise ValueError(
                f"Worksheet '{sheet_name}' is missing."
            )

        ws = wb[sheet_name]

        headers = [cell.value for cell in ws[1]]

        rows = []

        for values in ws.iter_rows(
            min_row=2,
            values_only=True
        ):

            if not any(v is not None for v in values):
                continue

            rows.append({
                h: v
                for h, v in zip(headers, values)
                if h is not None
            })

        return rows

    finally:
        wb.close()


def clean(value, fallback="—"):

    return fallback if value is None or value == "" else str(value)


def is_yes(value) -> bool:

    return str(value or "").strip().lower() in {
        "yes", "true", "1"
    }


def table(
    records: list[dict],
    columns: list[str] | None = None,
    max_rows: int = 100
):

    if not records:
        st.info(
            "No matching records are available in the current database."
        )
        return

    if columns is None:
        columns = list(
            dict.fromkeys(
                k for row in records for k in row.keys()
            )
        )

    columns = [
        c for c in columns
        if any(c in r for r in records)
    ]

    if not columns:
        st.info("No displayable fields found.")
        return

    head = "".join(
        f"<th>{escape(str(c))}</th>"
        for c in columns
    )

    body = []

    for row in records[:max_rows]:

        cells = "".join(
            f"<td>{escape(clean(row.get(c)))}</td>"
            for c in columns
        )

        body.append(f"<tr>{cells}</tr>")

    html = f"""
    <div style="overflow-x:auto;border:1px solid {BORDER};
    border-radius:12px;background:white;margin:8px 0 16px;">

    <table style="border-collapse:collapse;width:100%;
    font-size:12.5px;color:{DARK};">

    <thead>
    <tr style="background:{PALE};text-align:left">
    {head}
    </tr>
    </thead>

    <tbody>
    {''.join(body)}
    </tbody>

    </table>
    </div>

    <style>
    table th,table td {{
        padding:10px 12px;
        border-bottom:1px solid {BORDER};
        vertical-align:top;
        text-align:left;
    }}

    table th {{
        color:{GREEN};
        font-weight:700;
        white-space:nowrap;
    }}

    table tr:last-child td {{
        border-bottom:0;
    }}

    table tbody tr:nth-child(even) {{
        background:#FAFCFA;
    }}
    </style>
    """

    st.markdown(
        html,
        unsafe_allow_html=True
    )

    if len(records) > max_rows:
        st.caption(
            f"Showing {max_rows} of {len(records)} records."
        )


def card(label: str, value):

    if value is None or value == "":
        return

    st.markdown(
        f"""
        <div class='data-card'>
        <span style='color:{MUTED};font-size:12px'>
        {escape(label)}
        </span>
        <br>
        <b>{escape(str(value))}</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------- unit conversion helpers -----------------------------
#
# Pure math only -- these never touch the workbook and never convert
# between CO2-only and CO2e figures, since that depends on GHG
# accounting scope, not a fixed numeric factor.

GJ_TO_KWH = 277.7778
LB_TO_KG = 0.45359237
SHORT_TON_TO_T = 0.90718474
LB_PER_SHORT_TON_TO_KG_PER_T = LB_TO_KG / SHORT_TON_TO_T


def energy_to_kwh_per_t(value: float, unit: str) -> float:
    """Convert an energy-intensity value to kWh/t (canonical unit)."""

    if unit == "GJ/t":
        return value * GJ_TO_KWH

    if unit == "MJ/t":
        return value * GJ_TO_KWH / 1000

    if unit == "MJ/kg":
        # 1 MJ per kg of product is numerically the same as 1 GJ/t.
        return value * GJ_TO_KWH

    if unit == "kWh/t":
        return value

    raise ValueError(f"Unknown energy unit: {unit}")


def carbon_to_kg_per_t(value: float, unit: str) -> float:
    """Convert a carbon-intensity MASS value to kg/t (canonical unit).
    This never changes or infers the GHG basis (CO2 vs CO2e) -- that
    label is tracked separately and always echoed back as the user
    stated it."""

    if unit == "kg/t":
        return value

    if unit == "t/t":
        return value * 1000

    if unit == "g CO2 / kg product":
        return value

    if unit == "lb / short ton":
        return value * LB_PER_SHORT_TON_TO_KG_PER_T

    raise ValueError(f"Unknown carbon unit: {unit}")


# ----------------------------- favorites & recently viewed -----------------------------
#
# Session-only (not persisted to disk): favorites and recently viewed
# grades reset when the browser session ends.

MAX_RECENT_GRADES = 10


def _favorites() -> list[str]:

    return st.session_state.setdefault("favorite_grades", [])


def is_favorite(grade: str) -> bool:

    return grade in _favorites()


def toggle_favorite(grade: str) -> None:

    favs = _favorites()

    if grade in favs:
        favs.remove(grade)
    else:
        favs.append(grade)


def record_recent_grade(grade: str) -> None:

    recent = st.session_state.setdefault("recent_grades", [])

    if grade in recent:
        recent.remove(grade)

    recent.insert(0, grade)

    del recent[MAX_RECENT_GRADES:]


def go_to_grade(grade: str, target_page: str = "Material Explorer") -> None:
    """Used by Favorites / Recent / Compare Grades buttons to jump
    straight to a grade's full profile on Material Explorer."""

    st.session_state["selected_report_grade"] = grade
    st.session_state["_jump_page"] = target_page
    st.session_state["_sync_select"] = True
    st.rerun()


# ----------------------------- CSV export helpers -----------------------------

def _records_to_csv_bytes(
    records: list[dict],
    columns: list[str] | None = None
) -> bytes:

    if not records:
        return b""

    if columns is None:
        columns = list(
            dict.fromkeys(
                k for row in records for k in row.keys()
            )
        )

    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=columns,
        extrasaction="ignore"
    )

    writer.writeheader()

    for row in records:
        writer.writerow({
            c: clean(row.get(c), "")
            for c in columns
        })

    # utf-8-sig so the CSV opens with correct characters in Excel.
    return buffer.getvalue().encode("utf-8-sig")


def csv_download_button(
    records: list[dict],
    columns: list[str] | None,
    filename: str,
    key: str,
    label: str = "⬇️ Export CSV"
):

    if not records:
        return

    st.download_button(
        label,
        data=_records_to_csv_bytes(records, columns),
        file_name=filename,
        mime="text/csv",
        key=key
    )


def get_grades() -> list[str]:

    rows = read_sheet("Steel_Grade_Info")

    return sorted({
        str(r["Steel grade"]).strip()
        for r in rows
        if r.get("Steel grade")
    })


def get_grade(grade: str):

    return next(
        (
            r for r in read_sheet("Steel_Grade_Info")
            if str(r.get("Steel grade", "")).strip().lower()
            == grade.strip().lower()
        ),
        None
    )


def grade_routes(grade: str):

    return [
        r for r in read_sheet("Manufacturing_Routes")
        if str(r.get("Steel grade", "")).strip().lower()
        == grade.strip().lower()
    ]


def grade_energy(grade: str):

    return [
        r for r in read_sheet("Energy_Consumption")
        if str(r.get("Grade / applies to", "")).strip().lower()
        == grade.strip().lower()
        and is_yes(r.get("Grade-specific?"))
    ]


def grade_carbon(grade: str):

    matches = []

    for r in read_sheet("Carbon_Footprint"):

        scope = str(r.get("Data scope", ""))
        product = str(r.get("Applies to / product", ""))

        if (
            "GRADE-SPECIFIC" in scope.upper()
            and grade.lower() in (scope + " " + product).lower()
        ):
            matches.append(r)

    return matches


def energy_benchmarks():

    return [
        r for r in read_sheet("Energy_Consumption")
        if str(r.get("Record type", "")).strip().lower()
        == "general benchmark"
    ]


def carbon_benchmarks():

    return [
        r for r in read_sheet("Carbon_Footprint")
        if str(r.get("Data scope", "")).strip().lower()
        == "general industry"
    ]


# ----------------------------- material analysis -----------------------------

def render_grade_analysis(grade: str):

    info = get_grade(grade)

    if not info:
        st.error(
            f"{grade} was not found in the steel database."
        )
        return

    record_recent_grade(grade)

    header_col, star_col = st.columns([5, 1])

    header_col.subheader(f"Material profile · {grade}")

    if star_col.button(
        "★ Favorited" if is_favorite(grade) else "☆ Add favorite",
        key=f"fav_btn_{grade}",
        help="Toggle this grade as a favorite (see the Favorites page)"
    ):
        toggle_favorite(grade)
        st.rerun()

    a, b, c = st.columns(3)

    a.metric("Category", clean(info.get("Category")))
    b.metric("Specification", clean(info.get("Governing specification")))
    c.metric("Overall confidence", clean(info.get("Overall confidence")))

    st.markdown("#### Chemical composition")

    composition_fields = [
        "C (wt%)",
        "Mn (wt%)",
        "Si (wt%)",
        "Cr (wt%)",
        "Ni (wt%)",
        "Mo (wt%)",
        "Other elements (wt%)",
        "P / S max (typical)"
    ]

    comp = [
        {
            "Element / property": k,
            "Value": info.get(k)
        }
        for k in composition_fields
        if info.get(k) not in (None, "", "Not found")
    ]

    table(
        comp,
        ["Element / property", "Value"]
    )

    st.caption(
        f"Composition source/type: "
        f"{clean(info.get('Composition data type & source'))} · "
        f"Confidence: {clean(info.get('Composition confidence'))}"
    )

    st.markdown("#### Manufacturing route evidence")

    routes = grade_routes(grade)

    if routes:

        for i, route in enumerate(routes, 1):

            with st.expander(
                f"{clean(route.get('Production route'), f'Route {i}')} "
                f"· {clean(route.get('Route support status'))}",
                expanded=False
            ):

                st.write(
                    clean(
                        route.get(
                            "Evidence for route (what was actually found)"
                        )
                    )
                )

                table(
                    [route],
                    [
                        "Evidence level",
                        "Region",
                        "Raw materials",
                        "Casting",
                        "Rolling / forging",
                        "Heat treatment (typical)",
                        "Data scope",
                        "Source IDs",
                        "Confidence",
                        "Missing information"
                    ]
                )

    else:

        st.info(
            "No route evidence is linked to this grade."
        )

    st.markdown("#### Grade-specific energy")

    e = grade_energy(grade)

    if e:
        table(e)
    else:
        st.info(
            "No verified grade-specific energy value is available. "
            "Route-level industry benchmarks are shown on the Energy Analysis page."
        )

    st.markdown("#### Grade-specific carbon footprint")

    cf = grade_carbon(grade)

    if cf:
        table(cf)
    else:
        st.info(
            "No matching grade-specific carbon-footprint record was found. "
            "Do not substitute an industry average as a grade value."
        )

    st.markdown("#### Data gaps")

    card(
        "Route classification",
        info.get("Steelmaking route classification")
    )

    card(
        "Route evidence level",
        info.get("Route evidence level")
    )

    card(
        "Missing information",
        info.get("Missing information")
    )


# ----------------------------- report generation -----------------------------

def make_report_html(grade: str) -> str:

    info = get_grade(grade) or {}

    routes = grade_routes(grade)
    cf = grade_carbon(grade)
    energy = grade_energy(grade)

    rows = [
        ("Material grade", grade),
        ("Category", clean(info.get("Category"))),
        ("Specification", clean(info.get("Governing specification"))),
        ("Composition confidence", clean(info.get("Composition confidence"))),
        ("Route classification", clean(info.get("Steelmaking route classification"))),
        ("Overall confidence", clean(info.get("Overall confidence"))),
        ("Grade-specific energy records", str(len(energy))),
        ("Grade-specific carbon records", str(len(cf))),
        ("Route evidence records", str(len(routes))),
        ("Missing information", clean(info.get("Missing information"))),
    ]

    trs = "".join(
        f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>"
        for k, v in rows
    )

    route_rows = "".join(
        f"<li><b>{escape(clean(r.get('Production route')))}</b>: "
        f"{escape(clean(r.get('Evidence for route (what was actually found)')))}</li>"
        for r in routes
    ) or "<li>No route records found.</li>"

    return f"""
    <!doctype html>
    <html>
    <head>
    <meta charset='utf-8'>
    <title>{escape(grade)} material report</title>

    <style>
    body {{
        font-family:Arial,sans-serif;
        max-width:900px;
        margin:40px auto;
        color:#18352a;
        line-height:1.5;
    }}

    h1 {{color:#168653}}

    table {{
        border-collapse:collapse;
        width:100%;
    }}

    td,th {{
        border:1px solid #dce9e0;
        padding:10px;
        text-align:left;
        vertical-align:top;
    }}

    th {{
        background:#eaf5ee;
        width:30%;
    }}

    .note {{
        color:#687b70;
        font-size:13px;
    }}
    </style>

    </head>

    <body>

    <h1>MaterialAI · Material Summary</h1>

    <p class='note'>
    Generated {datetime.now().strftime('%d %b %Y, %H:%M')}
    · Based on the local steel database.
    </p>

    <h2>{escape(grade)}</h2>

    <table>{trs}</table>

    <h2>Manufacturing route evidence</h2>

    <ul>{route_rows}</ul>

    <p class='note'>
    This is a database summary, not a verified product-specific life-cycle assessment.
    Missing values remain missing; industry benchmarks must not be interpreted
    as grade-specific measurements.
    </p>

    </body>
    </html>
    """


# ----------------------------- load database -----------------------------

try:

    grades = get_grades()

    steel_rows = read_sheet("Steel_Grade_Info")
    route_rows = read_sheet("Manufacturing_Routes")

    e_bench = energy_benchmarks()
    cf_bench = carbon_benchmarks()

    references = read_sheet("References")

    db_error = None

except Exception as exc:

    grades = []
    steel_rows = []
    route_rows = []
    e_bench = []
    cf_bench = []
    references = []

    db_error = str(exc)


# ----------------------------- sidebar -----------------------------

with st.sidebar:

    st.markdown("# 🌿 MaterialAI")

    st.caption(
        "Materials intelligence & carbon insights"
    )

    st.divider()

    if "_jump_page" in st.session_state:
        st.session_state["workspace_radio"] = st.session_state.pop("_jump_page")

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Material Explorer",
            "Search & Filter",
            "Compare Grades",
            "Favorites",
            "AI Material Assistant",
            "AI Vision",
            "Manufacturing",
            "Energy Analysis",
            "Carbon Analysis",
            "Compare Routes",
            "Unit Converter",
            "Reports & Sources"
        ],
        label_visibility="collapsed",
        key="workspace_radio"
    )

    st.divider()

    st.markdown("**DATABASE STATUS**")

    if db_error:

        st.error(db_error)

    else:

        st.metric("Steel grades", len(grades))

        st.caption(
            f"{len(route_rows)} route evidence records "
            f"· {len(references)} references"
        )

    st.divider()

    st.markdown("**QUICK ACCESS**")

    _fav_count = len(st.session_state.get("favorite_grades", []))
    _recent_count = len(st.session_state.get("recent_grades", []))

    if _fav_count:
        st.caption(f"⭐ {_fav_count} favorite grade(s) · see Favorites")
    else:
        st.caption("⭐ No favorites yet")

    if _recent_count:
        st.caption(f"🕑 {_recent_count} recently viewed · see Favorites")

    st.caption("Development build · Steel dataset")


if db_error:

    st.error(
        f"The database could not be loaded: {db_error}"
    )

    st.stop()


# ----------------------------- page: overview -----------------------------

if page == "Overview":

    st.markdown(
        """
        <div class='hero'>
        <div class='hero-kicker'>Material intelligence workspace</div>

        <div class='hero-title'>
        Understand materials. Trace processes. Explore impact.
        </div>

        <p class='hero-sub'>
        A research dashboard for steel-grade information,
        manufacturing-route evidence, energy benchmarks
        and carbon-footprint references.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    grade_specific_cf = [
        r for r in read_sheet("Carbon_Footprint")
        if "GRADE-SPECIFIC" in str(r.get("Data scope", "")).upper()
    ]

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Steel grades", len(grades))
    m2.metric("Route records", len(route_rows))
    m3.metric("Energy benchmarks", len(e_bench))
    m4.metric("General CF benchmarks", len(cf_bench))

    st.caption(
        f"The current workbook contains {len(steel_rows)} steel-grade rows. "
        f"Grade-specific CF entries in the workbook: "
        f"{len(grade_specific_cf)} (includes variant records)."
    )

    st.divider()

    left, right = st.columns([1.35, 1])

    with left:

        st.subheader("Explore the workspace")

        for name, desc in [

            (
                "Material Explorer",
                "Search a steel grade and review composition, route evidence and known data gaps."
            ),

            (
                "AI Material Assistant",
                "Ask questions and receive AI-generated material analysis."
            ),

            (
                "AI Vision",
                "Use local or configured vision models for cautious image screening and microstructure observations."
            ),

            (
                "Energy & Carbon",
                "Review benchmark values with their routes, years, boundaries and confidence."
            ),

            (
                "Compare Routes",
                "Compare selected general-industry route benchmarks without presenting them as grade values."
            )

        ]:

            st.markdown(
                f"""
                <div class='data-card'>
                <b>{escape(name)}</b>
                <br>
                <span style='color:{MUTED};font-size:13px'>
                {escape(desc)}
                </span>
                </div>
                """,
                unsafe_allow_html=True
            )

    with right:

        st.subheader("Data integrity")

        st.info(
            "A steel grade does not uniquely determine its production route "
            "or footprint. Values depend on producer, region, electricity "
            "and fuel mix, product form and system boundary."
        )

        st.warning(
            "Industry averages and product-family figures are kept separate "
            "from grade-specific records. Missing data is not estimated "
            "or filled with invented values."
        )


# ----------------------------- page: material explorer -----------------------------

elif page == "Material Explorer":

    st.title("Material Explorer")

    st.markdown(
        """
        <p class='section-note'>
        Search the steel-grade knowledge base and inspect
        the evidence available for the selected grade.
        </p>
        """,
        unsafe_allow_html=True
    )

    if grades:

        if st.session_state.pop("_sync_select", False):

            jump_grade = st.session_state.get("selected_report_grade")

            if jump_grade in grades:
                st.session_state["material_explorer_select"] = jump_grade

        default = (
            grades.index("AISI 4140")
            if "AISI 4140" in grades
            else 0
        )

        selected = st.selectbox(
            "Select or search a steel grade",
            grades,
            index=default,
            key="material_explorer_select"
        )

        if st.button(
            "Analyze material",
            type="primary"
        ):

            st.session_state["selected_report_grade"] = selected

        active = st.session_state.get(
            "selected_report_grade",
            selected
        )

        render_grade_analysis(active)

        st.divider()

        active_info = get_grade(active) or {}

        csv_download_button(
            [active_info],
            None,
            f"{active.replace(' ', '_')}_grade_record.csv",
            key="explorer_csv",
            label="⬇️ Export this grade's record (CSV)"
        )

    else:

        st.warning(
            "No steel grades were found in the workbook."
        )


# ----------------------------- page: search & filter -----------------------------

elif page == "Search & Filter":

    st.title("Search & Filter")

    st.markdown(
        """
        <p class='section-note'>
        Filter the full steel-grade list by category and overall
        confidence, search by name, then export or open a match.
        </p>
        """,
        unsafe_allow_html=True
    )

    categories = sorted({
        str(r.get("Category")).strip()
        for r in steel_rows
        if r.get("Category")
    })

    confidences = sorted({
        str(r.get("Overall confidence")).strip()
        for r in steel_rows
        if r.get("Overall confidence")
    })

    f1, f2, f3 = st.columns([2, 2, 2])

    search_text = f1.text_input(
        "Search grade name",
        key="search_text"
    )

    category_filter = f2.multiselect(
        "Category",
        categories,
        key="search_category"
    )

    confidence_filter = f3.multiselect(
        "Overall confidence",
        confidences,
        key="search_confidence"
    )

    filtered_rows = []

    for row in steel_rows:

        grade_name = str(row.get("Steel grade", ""))

        if (
            search_text
            and search_text.strip().lower() not in grade_name.lower()
        ):
            continue

        if (
            category_filter
            and str(row.get("Category", "")) not in category_filter
        ):
            continue

        if (
            confidence_filter
            and str(row.get("Overall confidence", "")) not in confidence_filter
        ):
            continue

        filtered_rows.append(row)

    st.metric("Matching grades", len(filtered_rows))

    display_columns = [
        "Steel grade",
        "Category",
        "Governing specification",
        "Overall confidence",
        "Steelmaking route classification"
    ]

    table(filtered_rows, display_columns)

    csv_download_button(
        filtered_rows,
        display_columns,
        "filtered_steel_grades.csv",
        key="search_csv"
    )

    st.divider()

    st.subheader("Open a matching grade")

    if filtered_rows:

        pick = st.selectbox(
            "Choose from the filtered results",
            [str(r.get("Steel grade")) for r in filtered_rows],
            key="search_pick"
        )

        if st.button(
            "Open in Material Explorer",
            type="primary",
            key="search_open_btn"
        ):
            go_to_grade(pick)

    else:

        st.info(
            "No grades match the current filters."
        )


# ----------------------------- page: compare grades -----------------------------

elif page == "Compare Grades":

    st.title("Compare Grades")

    st.markdown(
        """
        <p class='section-note'>
        Select two or three steel grades to view composition,
        confidence and evidence counts side by side.
        </p>
        """,
        unsafe_allow_html=True
    )

    default_pick = grades[:2] if len(grades) >= 2 else grades

    chosen_grades = st.multiselect(
        "Select 2–3 grades to compare",
        grades,
        default=default_pick,
        max_selections=3,
        key="compare_grades_pick"
    )

    if len(chosen_grades) < 2:

        st.info(
            "Select at least two grades to compare."
        )

    else:

        composition_fields = [
            "C (wt%)", "Mn (wt%)", "Si (wt%)",
            "Cr (wt%)", "Ni (wt%)", "Mo (wt%)"
        ]

        cols = st.columns(len(chosen_grades))

        comparison_rows = []

        for col, g in zip(cols, chosen_grades):

            info = get_grade(g) or {}

            routes = grade_routes(g)
            energy = grade_energy(g)
            carbon = grade_carbon(g)

            with col:

                st.subheader(g)

                if st.button(
                    "★ Favorited" if is_favorite(g) else "☆ Favorite",
                    key=f"cmp_fav_{g}"
                ):
                    toggle_favorite(g)
                    st.rerun()

                st.caption(clean(info.get("Category")))

                st.metric(
                    "Overall confidence",
                    clean(info.get("Overall confidence"))
                )

                st.markdown("**Composition**")

                for field in composition_fields:

                    value = info.get(field)

                    if value not in (None, "", "Not found"):
                        st.write(f"{field}: {clean(value)}")

                st.markdown("**Evidence counts**")

                st.write(f"Manufacturing routes: {len(routes)}")
                st.write(f"Grade-specific energy records: {len(energy)}")
                st.write(f"Grade-specific carbon records: {len(carbon)}")

                if st.button(
                    "Open full profile",
                    key=f"cmp_open_{g}"
                ):
                    go_to_grade(g)

            comparison_rows.append({
                "Steel grade": g,
                "Category": clean(info.get("Category")),
                "Overall confidence": clean(info.get("Overall confidence")),
                "Manufacturing routes": len(routes),
                "Grade-specific energy records": len(energy),
                "Grade-specific carbon records": len(carbon),
            })

        st.divider()

        st.subheader("Comparison table")

        table(comparison_rows)

        csv_download_button(
            comparison_rows,
            None,
            "grade_comparison.csv",
            key="compare_csv"
        )


# ----------------------------- page: favorites -----------------------------

elif page == "Favorites":

    st.title("Favorites & Recently Viewed")

    st.markdown(
        """
        <p class='section-note'>
        Grades you've starred and grades you've recently opened.
        Kept for this browser session only.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.subheader("⭐ Favorites")

    favs = _favorites()

    if not favs:

        st.info(
            "No favorites yet. Star a grade from its profile page, "
            "or from Compare Grades, to add it here."
        )

    else:

        for g in list(favs):

            fcol1, fcol2, fcol3 = st.columns([3, 1, 1])

            fcol1.write(f"**{g}**")

            if fcol2.button("Open", key=f"fav_open_{g}"):
                go_to_grade(g)

            if fcol3.button("Remove", key=f"fav_remove_{g}"):
                toggle_favorite(g)
                st.rerun()

        csv_download_button(
            [{"Steel grade": g} for g in favs],
            None,
            "favorite_grades.csv",
            key="favorites_csv"
        )

    st.divider()

    st.subheader("🕑 Recently viewed")

    recent = st.session_state.get("recent_grades", [])

    if not recent:

        st.info(
            "No grades viewed yet this session."
        )

    else:

        for g in list(recent):

            rcol1, rcol2 = st.columns([4, 1])

            rcol1.write(g)

            if rcol2.button("Open", key=f"recent_open_{g}"):
                go_to_grade(g)

        if st.button(
            "Clear recently viewed",
            key="clear_recent_btn"
        ):
            st.session_state["recent_grades"] = []
            st.rerun()


# ----------------------------- page: AI material assistant -----------------------------

elif page == "AI Material Assistant":

    st.title("AI Material Assistant")

    st.markdown(
        """
        <p class='section-note'>
        Ask questions about materials, manufacturing processes,
        energy consumption and carbon footprints.
        </p>
        """,
        unsafe_allow_html=True
    )

    # Check Ollama connection

    try:

        ollama_status = check_ollama_status()

        if isinstance(ollama_status, dict):

            ai_running = ollama_status.get("running", False)

            if ai_running:

                st.success(
                    "AI Engine Connected · Gemma 3"
                )

            else:

                st.error(
                    "Ollama is not running. Start Ollama before using the AI assistant."
                )

                st.caption(
                    ollama_status.get(
                        "error",
                        "Connection unavailable."
                    )
                )

        else:

            ai_running = bool(ollama_status)

            if ai_running:
                st.success("AI Engine Connected · Gemma 3")
            else:
                st.error("Ollama is not running.")

    except Exception as exc:

        ai_running = False

        st.error(
            f"Could not check AI engine status: {exc}"
        )

    st.divider()

    st.subheader("Analyse a material")

    if not grades:

        st.warning(
            "No materials are available in the database."
        )

    else:

        selected_material = st.selectbox(
            "Select material",
            grades,
            index=(
                grades.index("AISI 4140")
                if "AISI 4140" in grades
                else 0
            ),
            key="ai_material"
        )

        with st.form("material_ai_form"):

            user_question = st.text_area(
                "What would you like to know?",
                value=(
                    "Analyse this material. Explain its chemical composition, "
                    "manufacturing process, energy consumption and carbon footprint. "
                    "Clearly distinguish grade-specific evidence from industry benchmarks."
                ),
                height=120,
                max_chars=2000
            )

            submitted = st.form_submit_button(
                "Analyse with MaterialAI",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if not user_question.strip():

                st.warning(
                    "Please enter a question."
                )

            elif not ai_running:

                st.error(
                    "Please start Ollama and try again."
                )

            elif not _check_rate_limit("material_assistant"):

                pass

            else:

                with st.spinner(
                    "MaterialAI is analysing your material..."
                ):

                    try:

                        result = ask_materialai(
                            user_question,
                            selected_material
                        )

                        st.session_state["material_ai_result"] = result

                    except Exception as exc:

                        st.session_state["material_ai_result"] = {
                            "success": False,
                            "error": str(exc)
                        }

        # Display analysis

        result = st.session_state.get(
            "material_ai_result"
        )

        if result:

            st.divider()

            if result.get("success"):

                st.subheader(
                    f"Analysis Results · {result.get('material', selected_material)}"
                )

                st.markdown(
                    result.get("answer", "No analysis was returned.")
                )

                st.divider()

                with st.expander(
                    "View retrieved database evidence"
                ):

                    evidence = result.get(
                        "evidence",
                        {}
                    )

                    st.json(evidence)

                st.caption(
                    "AI-generated explanation based on the available local database. "
                    "Verify source documents before using results in formal engineering or LCA work."
                )

            else:

                st.error(
                    "MaterialAI could not complete the analysis."
                )

                st.code(
                    result.get(
                        "error",
                        "Unknown error"
                    )
                )

        if st.button(
            "Clear previous analysis",
            key="clear_material_ai"
        ):

            st.session_state.pop(
                "material_ai_result",
                None
            )

            st.rerun()


# ----------------------------- page: AI vision -----------------------------

elif page == "AI Vision":

    st.title("AI Vision Studio")

    st.markdown(
        """
        <p class='section-note'>
        Image-based screening is an AI prediction,
        not a material test or grade certification.
        </p>
        """,
        unsafe_allow_html=True
    )

    vision_ui.render_vision_page(
        grades=grades,
        render_material_analysis=render_grade_analysis
    )


# ----------------------------- page: manufacturing -----------------------------

elif page == "Manufacturing":

    st.title("Manufacturing Route Intelligence")

    st.markdown(
        """
        <p class='section-note'>
        Explore the route evidence stored in the workbook.
        A route record may describe a product family or general industry
        practice rather than the exact selected grade.
        </p>
        """,
        unsafe_allow_html=True
    )

    grade_filter = st.selectbox(
        "Filter by steel grade",
        ["All grades"] + grades
    )

    route_filter = st.selectbox(
        "Filter by route",
        ["All routes"] + sorted({
            str(r.get("Production route"))
            for r in route_rows
            if r.get("Production route")
        })
    )

    filtered = route_rows

    if grade_filter != "All grades":

        filtered = [
            r for r in filtered
            if str(r.get("Steel grade", "")).lower()
            == grade_filter.lower()
        ]

    if route_filter != "All routes":

        filtered = [
            r for r in filtered
            if str(r.get("Production route", ""))
            == route_filter
        ]

    st.metric(
        "Matching route records",
        len(filtered)
    )

    mfg_columns = [
        "Record ID",
        "Steel grade",
        "Production route",
        "Route support status",
        "Evidence level",
        "Region",
        "Data scope",
        "Source IDs",
        "Confidence"
    ]

    table(filtered, mfg_columns)

    csv_download_button(
        filtered,
        mfg_columns,
        "manufacturing_routes.csv",
        key="manufacturing_csv"
    )

    with st.expander("Read full route details"):

        table(filtered)


# ----------------------------- page: energy -----------------------------

elif page == "Energy Analysis":

    st.title("Energy Analysis")

    st.markdown(
        """
        <p class='section-note'>
        General-industry energy benchmarks.
        These are not grade-specific energy measurements.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "Check the unit and system boundary before comparing records. "
        "Total energy in GJ/t is not interchangeable with electricity-only kWh/t."
    )

    energy_columns = [
        "Record ID",
        "Grade / applies to",
        "Production route",
        "Region",
        "Year",
        "Electricity (kWh/t)",
        "Total energy (GJ/t)",
        "Total energy (kWh/t, formula)",
        "System boundary",
        "Confidence"
    ]

    table(e_bench, energy_columns)

    csv_download_button(
        e_bench,
        energy_columns,
        "energy_benchmarks.csv",
        key="energy_csv"
    )

    st.subheader("Route benchmark view")

    numeric = [
        (
            r.get("Production route"),
            r.get("Total energy (GJ/t)"),
            r.get("Record ID")
        )
        for r in e_bench
        if isinstance(
            r.get("Total energy (GJ/t)"),
            (int, float)
        )
    ]

    if numeric:

        max_value = max(
            float(x[1])
            for x in numeric
        )

        for route, value, rid in numeric:

            st.markdown(
                f"""
                **{escape(str(route))}** · {value:g} GJ/t
                <span class='tag'>{escape(str(rid))}</span>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                min(float(value) / max_value, 1.0)
            )

    else:

        st.info(
            "No numeric total-energy benchmarks are available to chart."
        )


# ----------------------------- page: carbon -----------------------------

elif page == "Carbon Analysis":

    st.title("Carbon Footprint Analysis")

    st.markdown(
        """
        <p class='section-note'>
        General-industry steelmaking benchmarks, with the reported
        GHG basis and lifecycle boundary preserved.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.warning(
        "CO₂-only figures and expanded CO₂e figures are different indicators. "
        "Compare only records with compatible GHG basis, units and boundaries."
    )

    carbon_columns = [
        "Record ID",
        "Applies to / product",
        "Production route",
        "Region",
        "Year of data / reference",
        "Carbon footprint (kg CO2e/t, formula)",
        "GHG basis",
        "Lifecycle boundary",
        "Confidence"
    ]

    table(cf_bench, carbon_columns)

    csv_download_button(
        cf_bench,
        carbon_columns,
        "carbon_benchmarks.csv",
        key="carbon_csv"
    )

    st.subheader(
        "General-industry expanded-GHG route references"
    )

    expanded = [
        r for r in cf_bench
        if str(r.get("GHG basis", "")).strip().lower() == "co2e"
        and isinstance(
            r.get("Carbon footprint (kg CO2e/t, formula)"),
            (int, float)
        )
    ]

    if expanded:

        max_value = max(
            float(r["Carbon footprint (kg CO2e/t, formula)"])
            for r in expanded
        )

        for r in expanded:

            value = float(
                r["Carbon footprint (kg CO2e/t, formula)"]
            )

            st.markdown(
                f"""
                **{escape(clean(r.get('Production route')))}**
                · {value:,.0f} kg CO₂e/t
                <span class='tag'>{escape(clean(r.get('Record ID')))}</span>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                min(value / max_value, 1.0)
            )

    else:

        st.info(
            "No expanded-CO₂e route benchmarks found."
        )


# ----------------------------- page: compare routes -----------------------------

elif page == "Compare Routes":

    st.title("Compare Steelmaking Routes")

    st.markdown(
        """
        <p class='section-note'>
        Comparison uses general-industry reference records only.
        It does not predict the footprint of a selected steel grade.
        </p>
        """,
        unsafe_allow_html=True
    )

    route_records = [
        r for r in cf_bench
        if str(r.get("GHG basis", "")).strip().lower() == "co2e"
        and str(r.get("Production route", "")).strip().lower() != "all routes"
        and isinstance(
            r.get("Carbon footprint (kg CO2e/t, formula)"),
            (int, float)
        )
    ]

    if route_records:

        seen = set()
        chosen = []

        for r in route_records:

            route = str(
                r.get("Production route", "Unknown")
            )

            if route not in seen:

                seen.add(route)
                chosen.append(r)

        max_value = max(
            float(r["Carbon footprint (kg CO2e/t, formula)"])
            for r in chosen
        )

        for r in chosen:

            route = clean(
                r.get("Production route")
            )

            value = float(
                r["Carbon footprint (kg CO2e/t, formula)"]
            )

            st.markdown(
                f"""
                **{escape(route)}**
                <span class='tag'>{escape(clean(r.get('Record ID')))}</span>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div style='display:flex;justify-content:space-between;
                color:{DARK};font-size:13px'>
                <span>General-industry reference</span>
                <b>{value:,.0f} kg CO₂e/t</b>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(
                min(value / max_value, 1.0)
            )

            st.caption(
                f"{clean(r.get('GHG basis'))} · "
                f"{clean(r.get('Lifecycle boundary'))} · "
                f"Confidence: {clean(r.get('Confidence'))}"
            )

            st.divider()

        compare_columns = [
            "Record ID",
            "Production route",
            "Region",
            "Year of data / reference",
            "Carbon footprint (kg CO2e/t, formula)",
            "GHG basis",
            "Lifecycle boundary",
            "Confidence"
        ]

        table(chosen, compare_columns)

        csv_download_button(
            chosen,
            compare_columns,
            "route_comparison.csv",
            key="route_compare_csv"
        )

    else:

        st.info(
            "No comparable expanded-GHG route records found in the current workbook."
        )


# ----------------------------- page: unit converter -----------------------------

elif page == "Unit Converter":

    st.title("Unit Converter")

    st.markdown(
        """
        <p class='section-note'>
        Quick reference conversions for energy and carbon-intensity
        units. These convert units only — they never convert between
        CO₂-only and CO₂e figures, since that depends on GHG accounting
        scope, not a fixed numeric factor.
        </p>
        """,
        unsafe_allow_html=True
    )

    tab_energy, tab_carbon = st.tabs(
        ["Energy intensity", "Carbon intensity"]
    )

    with tab_energy:

        st.subheader("Energy per tonne of product")

        ecol_in, ecol_unit = st.columns([2, 1])

        energy_value = ecol_in.number_input(
            "Value",
            min_value=0.0,
            value=1.0,
            step=0.1,
            key="energy_conv_value"
        )

        energy_unit = ecol_unit.selectbox(
            "Unit",
            ["GJ/t", "MJ/t", "MJ/kg", "kWh/t"],
            key="energy_conv_unit"
        )

        kwh_per_t = energy_to_kwh_per_t(energy_value, energy_unit)

        er1, er2, er3, er4 = st.columns(4)

        er1.metric("GJ/t", f"{kwh_per_t / GJ_TO_KWH:.4g}")
        er2.metric("MJ/t", f"{kwh_per_t / GJ_TO_KWH * 1000:.4g}")
        er3.metric("MJ/kg", f"{kwh_per_t / GJ_TO_KWH:.4g}")
        er4.metric("kWh/t", f"{kwh_per_t:.4g}")

        st.caption(
            "1 GJ = 277.7778 kWh. MJ/kg and GJ/t are numerically identical "
            "(per tonne of product)."
        )

    with tab_carbon:

        st.subheader("Mass of CO₂ (or CO₂e) per unit of product")

        st.warning(
            "This converts MASS UNITS only (kg, t, g, lb). It does NOT "
            "convert between CO₂-only and CO₂e — those represent "
            "different GHG accounting scopes and are not interchangeable "
            "by a fixed factor."
        )

        ghg_basis = st.radio(
            "What does your figure represent?",
            ["CO2 only", "CO2e (expanded GHG basis)"],
            horizontal=True,
            key="carbon_conv_basis"
        )

        basis_label = (
            "CO2" if ghg_basis.startswith("CO2 only") else "CO2e"
        )

        ccol_in, ccol_unit = st.columns([2, 1])

        carbon_value = ccol_in.number_input(
            "Value",
            min_value=0.0,
            value=1.0,
            step=0.1,
            key="carbon_conv_value"
        )

        carbon_unit = ccol_unit.selectbox(
            "Unit",
            ["kg/t", "t/t", "g CO2 / kg product", "lb / short ton"],
            key="carbon_conv_unit"
        )

        kg_per_t = carbon_to_kg_per_t(carbon_value, carbon_unit)

        cr1, cr2, cr3, cr4 = st.columns(4)

        cr1.metric(f"kg {basis_label}/t", f"{kg_per_t:.4g}")
        cr2.metric(f"t {basis_label}/t", f"{kg_per_t / 1000:.4g}")
        cr3.metric(f"g {basis_label}/kg product", f"{kg_per_t:.4g}")
        cr4.metric(
            f"lb {basis_label}/short ton",
            f"{kg_per_t / LB_PER_SHORT_TON_TO_KG_PER_T:.4g}"
        )

        st.caption(
            f"Basis as entered: {ghg_basis}. This label is echoed back "
            "exactly as selected and is never inferred or converted."
        )


# ----------------------------- page: reports and sources -----------------------------

elif page == "Reports & Sources":

    st.title("Reports & Data Sources")

    st.markdown(
        """
        <p class='section-note'>
        Export a concise HTML summary for a selected steel grade
        and inspect the source register.
        </p>
        """,
        unsafe_allow_html=True
    )

    selected = st.selectbox(
        "Choose a grade for the summary report",
        grades,
        index=(
            grades.index("AISI 4140")
            if "AISI 4140" in grades
            else 0
        )
    )

    st.download_button(
        "Download material summary (HTML)",
        data=make_report_html(selected),
        file_name=f"{selected.replace(' ', '_')}_material_summary.html",
        mime="text/html",
        type="primary"
    )

    st.caption(
        "The report summarizes database coverage and route evidence. "
        "It does not calculate a new footprint or replace a product-specific LCA."
    )

    st.divider()

    st.subheader("Reference register")

    table(
        references,
        [
            "Source ID",
            "Title / content used",
            "Publisher",
            "URL",
            "Source type",
            "Primary / secondary",
            "Date accessed"
        ]
    )


# ----------------------------- footer -----------------------------

st.divider()

st.caption(
    "MaterialAI · Research dashboard · Values and evidence are limited "
    "to the current workbook. Verify source documents before using "
    "results in formal LCA or engineering decisions."
)
