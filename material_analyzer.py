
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


def analyze_material(grade_name):

    print("\n====================================")
    print("       MATERIAL ANALYSIS REPORT")
    print("====================================")

    print("\nSearching for:", grade_name)

    # 1. Steel information
    steel = search_steel_grade(grade_name)

    if not steel:
        print("\nSteel grade not found.")
        return

    print("\n--- STEEL INFORMATION ---")

    for key, value in steel.items():
        if value is not None:
            print(f"{key}: {value}")

    # 2. Manufacturing routes
    routes = get_manufacturing_routes(grade_name)

    print("\n--- MANUFACTURING ROUTES ---")

    if routes:
        for route in routes:
            print(
                route.get("Production route"),
                "| Evidence:",
                route.get("Evidence level"),
                "| Region:",
                route.get("Region")
            )
    else:
        print("No route records found.")

    # 3. Grade-specific energy
    energy = get_energy_data(grade_name)

    print("\n--- GRADE-SPECIFIC ENERGY ---")
    print("Records found:", len(energy))

    # 4. Grade-specific carbon footprint
    carbon = get_carbon_data(grade_name)

    print("\n--- GRADE-SPECIFIC CARBON FOOTPRINT ---")
    print("Records found:", len(carbon))

    # 5. Industry benchmarks
    energy_benchmarks = get_energy_benchmarks()
    carbon_benchmarks = get_carbon_benchmarks()

    print("\n--- INDUSTRY ENERGY BENCHMARKS ---")

    for record in energy_benchmarks:
        print(
            record.get("Production route"),
            "|",
            record.get("Total energy (GJ/t)"),
            "GJ/t"
        )

    print("\n--- INDUSTRY CARBON BENCHMARKS ---")

    for record in carbon_benchmarks:
        print(
            record.get("Production route"),
            "|",
            record.get("Carbon footprint (kg CO2e/t, formula)"),
            "kg CO2e/t"
        )

    print("\n====================================")
    print("          ANALYSIS COMPLETE")
    print("====================================")


if __name__ == "__main__":

    grade = input("Enter material grade: ").strip()

    analyze_material(grade)
