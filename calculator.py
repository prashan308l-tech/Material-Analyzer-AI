

def calculate_carbon_footprint(activities):

    total_emissions = 0

    print("\n===== CARBON FOOTPRINT REPORT =====")

    for activity in activities:

        name = activity["name"]
        quantity = activity["quantity"]
        unit = activity["unit"]
        emission_factor = activity["emission_factor"]

        emissions = quantity * emission_factor
        total_emissions += emissions

        print(f"\nActivity: {name}")
        print(f"Consumption: {quantity} {unit}")
        print(f"Emission factor: {emission_factor} kg CO2e/{unit}")
        print(f"Emissions: {emissions:.2f} kg CO2e")

    print("\n-----------------------------------")
    print(f"TOTAL: {total_emissions:.2f} kg CO2e")
    print("-----------------------------------")

    return total_emissions


def calculate_per_tonne(activities):

    total = calculate_carbon_footprint(activities)

    print("\nRESULT PER TONNE OF STEEL")
    print(f"{total:.2f} kg CO2e per tonne")


if __name__ == "__main__":

    # Illustrative test values only
    activities = [
        {
            "name": "Electricity",
            "quantity": 100,
            "unit": "kWh",
            "emission_factor": 0.70
        },
        {
            "name": "Natural gas",
            "quantity": 20,
            "unit": "units",
            "emission_factor": 2.0
        }
    ]

    calculate_per_tonne(activities)
