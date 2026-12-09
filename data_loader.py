

from openpyxl import load_workbook

file_path = "data/steel_data.xlsx"

def load_steel_data():
    workbook = load_workbook(file_path, data_only=True)

    sheet = workbook["Steel_Grade_Info"]

    print("Excel loaded successfully!")

    print("Total records:", sheet.max_row - 1)

    print("\nFirst 10 steel grades:")

    for row in sheet.iter_rows(
        min_row=2,
        max_row=11,
        values_only=True
    ):
        print(row)

    return workbook


if __name__ == "__main__":
    load_steel_data()
