
from pathlib import Path
from openpyxl import load_workbook


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "steel_data.xlsx"


# ==========================================
# 1. LOAD WORKSHEET
# ==========================================

def load_sheet(sheet_name):

    if not FILE_PATH.exists():
        raise FileNotFoundError(
            f"Excel database not found: {FILE_PATH}"
        )

    workbook = load_workbook(
        FILE_PATH,
        data_only=True,
        read_only=True
    )

    if sheet_name not in workbook.sheetnames:
        workbook.close()
        raise ValueError(
            f"Worksheet not found: {sheet_name}"
        )

    sheet = workbook[sheet_name]

    headers = [
        cell.value for cell in sheet[1]
    ]

    return workbook, sheet, headers


# ==========================================
# 2. NORMALIZE TEXT
# ==========================================

def normalize(value):

    if value is None:
        return ""

    return str(value).strip().lower()


# ==========================================
# 3. FIND MATERIAL NAME IN RECORD
# ==========================================

def record_matches_grade(record, grade_name):

    possible_columns = [
        "Steel grade",
        "Grade / applies to",
        "Applies to / product",
        "Material / grade",
        "Grade",
        "Steel Grade"
    ]

    requested_grade = normalize(grade_name)

    for column in possible_columns:

        value = record.get(column)

        if normalize(value) == requested_grade:
            return True

    return False


# ==========================================
# 4. SEARCH STEEL GRADE INFORMATION
# ==========================================

def search_steel_grade(grade_name):

    workbook, sheet, headers = load_sheet(
        "Steel_Grade_Info"
    )

    try:

        for row in sheet.iter_rows(
            min_row=2,
            values_only=True
        ):

            record = dict(zip(headers, row))

            if record_matches_grade(
                record,
                grade_name
            ):
                return record

        return None

    finally:
        workbook.close()


# ==========================================
# 5. SEARCH MANUFACTURING ROUTES
# ==========================================

def get_manufacturing_routes(grade_name):

    workbook, sheet, headers = load_sheet(
        "Manufacturing_Routes"
    )

    results = []

    try:

        for row in sheet.iter_rows(
            min_row=2,
            values_only=True
        ):

            record = dict(zip(headers, row))

            if record_matches_grade(
                record,
                grade_name
            ):
                results.append(record)

        return results

    finally:
        workbook.close()


# ==========================================
# 6. SEARCH ENERGY AND CARBON RECORDS
# ==========================================

def search_sheet_records(sheet_name, grade_name):

    workbook, sheet, headers = load_sheet(
        sheet_name
    )

    results = []

    try:

        for row in sheet.iter_rows(
            min_row=2,
            values_only=True
        ):

            record = dict(zip(headers, row))

            if record_matches_grade(
                record,
                grade_name
            ):
                results.append(record)

        return results

    finally:
        workbook.close()


# ==========================================
# 7. GET ENERGY DATA
# ==========================================

def get_energy_data(grade_name):

    return search_sheet_records(
        "Energy_Consumption",
        grade_name
    )


# ==========================================
# 8. GET CARBON FOOTPRINT DATA
# ==========================================

def get_carbon_data(grade_name):

    return search_sheet_records(
        "Carbon_Footprint",
        grade_name
    )


# ==========================================
# 9. DISPLAY RECORDS
# ==========================================

def display_records(title, records):

    print(f"\n--- {title} ---")

    if not records:

        print("No exact grade-specific records found.")
        return

    for index, record in enumerate(
        records,
        start=1
    ):

        print(f"\nRecord {index}:")

        for key, value in record.items():

            if value is not None:
                print(f"{key}: {value}")


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    grade = input(
        "Enter steel grade (e.g. AISI 4140): "
    ).strip()

    print("\nSearching database...")

    try:

        material = search_steel_grade(grade)

        if material:
            display_records(
                "STEEL INFORMATION",
                [material]
            )
        else:
            print("\nSteel grade not found.")

        routes = get_manufacturing_routes(grade)

        display_records(
            "MANUFACTURING ROUTES",
            routes
        )

        energy = get_energy_data(grade)

        display_records(
            "ENERGY CONSUMPTION",
            energy
        )

        carbon = get_carbon_data(grade)

        display_records(
            "CARBON FOOTPRINT",
            carbon
        )

    except Exception as error:

        print("\nAn error occurred:", error)
