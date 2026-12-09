
import json
import os
import requests

from analysis import (
    search_steel_grade,
    get_manufacturing_routes,
    get_energy_data,
    get_carbon_data
)

from benchmark_analysis import (
    get_energy_benchmarks,
    get_carbon_benchmarks
)


# ==========================================
# CONFIGURATION
# ==========================================

GEMINI_MODEL = "gemini-3.5-flash-lite"

GEMINI_API_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)


# ==========================================
# GEMINI API KEY
# ==========================================

def get_gemini_api_key():

    # Read from Streamlit Secrets
    try:
        import streamlit as st

        key = st.secrets.get("GEMINI_API_KEY", "")

        if key:
            return key

    except Exception:
        pass

    # Environment variable fallback
    return os.getenv("GEMINI_API_KEY", "")


# ==========================================
# 1. SAFE DATA COMPACTION
# ==========================================

def compact_value(value, depth=0):

    if depth > 4:
        return str(value)[:150]

    if isinstance(value, dict):

        result = {}

        for key, item in list(value.items())[:22]:
            result[str(key)] = compact_value(
                item, depth + 1
            )

        return result

    if isinstance(value, (list, tuple)):

        return [
            compact_value(item, depth + 1)
            for item in value[:8]
        ]

    if isinstance(value, str):
        return value[:400]

    if isinstance(value, (int, float, bool)) or value is None:
        return value

    return str(value)[:200]


# ==========================================
# 2. RETRIEVE MATERIAL DATA
# ==========================================

def retrieve_material_context(material_name):

    context = {
        "material": material_name,
        "material_information": None,
        "manufacturing_routes": [],
        "grade_energy_data": [],
        "grade_carbon_data": [],
        "industry_energy_benchmarks": [],
        "industry_carbon_benchmarks": [],
        "limitations": []
    }

    # Material information
    try:

        context["material_information"] = (
            search_steel_grade(material_name)
        )

    except Exception as error:

        context["limitations"].append(
            f"Material retrieval failed: {error}"
        )

    # Manufacturing routes
    try:

        context["manufacturing_routes"] = (
            get_manufacturing_routes(material_name) or []
        )

    except Exception as error:

        context["limitations"].append(
            f"Manufacturing retrieval failed: {error}"
        )

    # Grade-specific energy
    try:

        context["grade_energy_data"] = (
            get_energy_data(material_name) or []
        )

    except Exception as error:

        context["limitations"].append(
            f"Energy retrieval failed: {error}"
        )

    # Grade-specific carbon footprint
    try:

        context["grade_carbon_data"] = (
            get_carbon_data(material_name) or []
        )

    except Exception as error:

        context["limitations"].append(
            f"Carbon retrieval failed: {error}"
        )

    # Industry energy benchmarks
    try:

        context["industry_energy_benchmarks"] = (
            get_energy_benchmarks() or []
        )

    except Exception as error:

        context["limitations"].append(
            f"Energy benchmark retrieval failed: {error}"
        )

    # Industry carbon benchmarks
    try:

        context["industry_carbon_benchmarks"] = (
            get_carbon_benchmarks() or []
        )

    except Exception as error:

        context["limitations"].append(
            f"Carbon benchmark retrieval failed: {error}"
        )

    # Missing evidence checks
    if not context["material_information"]:

        context["limitations"].append(
            "No matching material record found."
        )

    if not context["grade_energy_data"]:

        context["limitations"].append(
            "No grade-specific energy data available."
        )

    if not context["grade_carbon_data"]:

        context["limitations"].append(
            "No grade-specific carbon footprint available."
        )

    if not context["manufacturing_routes"]:

        context["limitations"].append(
            "No matching manufacturing route records found."
        )

    return context


# ==========================================
# 3. PREPARE EVIDENCE FOR AI
# ==========================================

def prepare_evidence(context):

    evidence = {

        "material": context["material"],

        "material_information": compact_value(
            context["material_information"]
        ),

        "manufacturing_routes": compact_value(
            context["manufacturing_routes"]
        ),

        "grade_energy_data": compact_value(
            context["grade_energy_data"]
        ),

        "grade_carbon_data": compact_value(
            context["grade_carbon_data"]
        ),

        "industry_energy_benchmarks": compact_value(
            context["industry_energy_benchmarks"]
        ),

        "industry_carbon_benchmarks": compact_value(
            context["industry_carbon_benchmarks"]
        ),

        "limitations": context["limitations"]
    }

    return evidence


# ==========================================
# 4. BUILD EVIDENCE-CONTROLLED PROMPT
# ==========================================

def build_agent_prompt(user_question, context):

    evidence = prepare_evidence(context)

    context_json = json.dumps(
        evidence,
        indent=2,
        ensure_ascii=False,
        default=str
    )

    system_instruction = """
You are MaterialAI, a scientific materials and
environmental analysis assistant.

Your answers must be evidence-based.

STRICT RULES:

1. Never invent numerical values or sources.

2. Distinguish:
   - Exact grade-specific evidence
   - Product-family evidence
   - General industry benchmarks
   - General scientific knowledge
   - Unknown information

3. Product-family evidence does not prove that
   the exact steel grade uses that process.

4. Never describe a manufacturing route as
   dominant or confirmed without direct evidence.

5. Never transfer recycled content percentages
   from one producer or product to another grade.

6. Do not invent grade-specific heat treatments,
   alloying sequences or manufacturing steps.

7. For energy data:
   - Preserve GJ/t and kWh/t separately.
   - 1 GJ = 277.7778 kWh.
   - Preserve the system boundary.
   - Do not describe total energy as electricity.

8. CARBON FOOTPRINT RULES:

   Read these fields carefully:
   - GHG basis
   - Reported unit
   - Carbon footprint value
   - Lifecycle boundary
   - Production route

   If GHG basis says "CO2 only":
   You MUST call the result CO2 only.
   NEVER call it CO2e.

   If GHG basis says "CO2e":
   You may call it CO2e.

   The following are different:
   - 690 kg CO2/t = 0.69 t CO2/t
   - 710 kg CO2e/t = 0.71 t CO2e/t

   Do not interchange these values.

   For BF-BOF:
   - 2340 kg CO2/t is CO2 only.
   - 2670 kg CO2e/t is expanded GHG.

   For scrap EAF:
   - 690 kg CO2/t is CO2 only.
   - 710 kg CO2e/t is expanded GHG.

   These are general industry benchmarks,
   NOT AISI 4140-specific measurements.

9. MANUFACTURING KNOWLEDGE:

   Clearly distinguish the blast furnace and
   basic oxygen furnace.

   Blast furnace:
   Iron ore, coke and fluxes are used to produce
   hot metal.

   Basic oxygen furnace:
   Oxygen is blown into hot metal, usually with
   scrap, to produce steel.

   Do not describe iron ore reduction as a
   basic oxygen furnace operation.

10. Never claim a particular producer, region,
    manufacturing route or year without evidence.

11. Preserve original source IDs, year, region,
    functional unit and system boundary.

12. Crude-steel benchmarks must not be presented
    as finished bar or rolled-product footprints.

13. If grade-specific information is unavailable,
    explicitly state:
    "Insufficient grade-specific evidence."

14. Missing data does not mean zero.

15. Never infer the presence of an element when its
    composition is marked "Not specified".

16. Never apply recycled content percentages from
    product-family evidence to the requested grade.

17. Never say a grade uses both EAF and BF-BOF
    unless exact-grade evidence confirms this.

18. Blast furnace produces hot metal from iron-bearing
    materials using a reducing agent and fluxes.

19. Basic Oxygen Furnace converts hot metal, usually
    with some scrap, into steel.

20. Typical heat treatment must be labelled as general
    materials-processing knowledge, not verified
    manufacturing history of the requested grade.

OUTPUT STRUCTURE:

# Material Overview

# Chemical Composition and Properties

# Manufacturing Process
Separate verified evidence from general knowledge.

# Energy Consumption
Separate grade-specific figures from benchmarks.

# Carbon Footprint
Separate CO2-only and CO2e figures.
Preserve original units and boundaries.

# Evidence Quality and Limitations

# Conclusion

Be scientifically accurate.
Never guess to make an answer look complete.
"""

    user_instruction = f"""
USER QUESTION:
{user_question}

MATERIAL:
{context["material"]}

DATABASE EVIDENCE:
{context_json}

Analyse the material using the supplied evidence.

Important:
- Do not convert benchmarks into grade-specific data.
- Read the GHG basis before reporting carbon figures.
- Keep CO2 and CO2e separate.
- Identify unsupported assumptions.
- Clearly explain missing information.
"""

    return system_instruction, user_instruction


# ==========================================
# 5. CALL GEMINI AI MODEL
# ==========================================

def generate_ai_response(
    system_instruction,
    user_instruction
):

    api_key = get_gemini_api_key()

    if not api_key:

        raise RuntimeError(
            "Gemini API key not found. "
            "Check your .streamlit/secrets.toml file."
        )

    payload = {

        "systemInstruction": {
            "parts": [
                {
                    "text": system_instruction
                }
            ]
        },

        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": user_instruction
                    }
                ]
            }
        ],

        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 3000
        }
    }

    headers = {

        "Content-Type": "application/json",

        "x-goog-api-key": api_key
    }

    try:

        response = requests.post(
            GEMINI_API_URL,
            headers=headers,
            json=payload,
            timeout=180
        )

        if response.status_code != 200:

            raise RuntimeError(
                f"Gemini API error ({response.status_code}): "
                f"{response.text[:1000]}"
            )

        result = response.json()

        candidates = result.get("candidates", [])

        if not candidates:

            raise RuntimeError(
                "Gemini returned no response. "
                "The request may have been blocked or rejected."
            )

        parts = candidates[0].get(
            "content", {}
        ).get("parts", [])

        answer = "\n".join(
            part.get("text", "")
            for part in parts
            if part.get("text")
        )

        if not answer.strip():

            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return answer

    except requests.exceptions.Timeout:

        raise RuntimeError(
            "Gemini API request timed out. Please try again."
        )

    except requests.exceptions.ConnectionError:

        raise RuntimeError(
            "Cannot connect to Gemini API. "
            "Check your internet connection."
        )


# ==========================================
# 6. MAIN MATERIALAI AGENT
# ==========================================

def ask_materialai(user_question, material_name):

    print("\nMaterialAI is analysing your request...")

    # Step 1: Retrieve data
    print("\n[1/3] Retrieving material information...")

    context = retrieve_material_context(material_name)

    # Step 2: Prepare evidence
    print("[2/3] Verifying and preparing evidence...")

    system_instruction, user_instruction = (
        build_agent_prompt(
            user_question,
            context
        )
    )

    # Step 3: AI analysis
    print("[3/3] Generating Gemini AI explanation...")

    try:

        answer = generate_ai_response(
            system_instruction,
            user_instruction
        )

        return {
            "success": True,
            "material": material_name,
            "answer": answer,
            "evidence": context,
            "error": None
        }

    except Exception as error:

        error_message = str(error)

        print("\nMATERIALAI ERROR:", error_message)

        return {
            "success": False,
            "material": material_name,
            "answer": "",
            "evidence": context,
            "error": error_message
        }


# ==========================================
# 7. GEMINI HEALTH CHECK
# ==========================================

# Function name retained for compatibility
# with the existing app.py import.

def check_ollama_status():

    api_key = get_gemini_api_key()

    if not api_key:

        return {
            "running": False,
            "models": [],
            "error": "Gemini API key is missing."
        }

    try:

        response = requests.get(
            f"https://generativelanguage.googleapis.com/"
            f"v1beta/models/{GEMINI_MODEL}",

            headers={
                "x-goog-api-key": api_key
            },

            timeout=15
        )

        response.raise_for_status()

        return {
            "running": True,
            "models": [GEMINI_MODEL]
        }

    except Exception as error:

        return {
            "running": False,
            "models": [],
            "error": str(error)
        }
