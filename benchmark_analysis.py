
from pathlib import Path
from openpyxl import load_workbook

BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "steel_data.xlsx"


def get_benchmark_records(sheet_name):

    if not FILE_PATH.exists():
        raise FileNotFoundError(
            f"Excel database not found: {FILE_PATH}"
        )

    workbook = load_workbook(
        FILE_PATH,
        data_only=True
    )

    try:

        if sheet_name not in workbook.sheetnames:
            raise ValueError(
                f"Worksheet not found: {sheet_name}"
            )

        sheet = workbook[sheet_name]

        headers = [
            cell.value
            for cell in sheet[1]
        ]

        results = []

        for row in sheet.iter_rows(
            min_row=2,
            values_only=True
        ):

            record = dict(zip(headers, row))

            # Skip completely empty records
            if any(value is not None for value in row):
                results.append(record)

        return results

    finally:
        workbook.close()


def get_energy_benchmarks():

    return get_benchmark_records(
        "Energy_Consumption"
    )


def get_carbon_benchmarks():

    return get_benchmark_records(
        "Carbon_Footprint"
    )


if __name__ == "__main__":

    print("\nENERGY BENCHMARKS")

    for record in get_energy_benchmarks():
        print(record)

    print("\nCARBON BENCHMARKS")

    for record in get_carbon_benchmarks():
        print(record)
