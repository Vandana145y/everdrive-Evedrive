
import pandas as pd

# Load datasets
costs_df = pd.read_csv("kit/data/costs.csv")
predictions = pd.read_csv("part3_probabilities.csv")
upcoming = pd.read_csv("kit/data/upcoming.csv")

# Convert costs into dictionary
costs = dict(zip(costs_df["item"], costs_df["cost"]))

breakdown_cost = costs["roadside_breakdown"]
service_cost = costs["planned_service"]
effectiveness = costs["service_effectiveness_pct"] / 100
daily_limit = int(costs["services_per_day"])

# Merge predictions with upcoming data
data = upcoming.merge(
    predictions,
    on="row_id",
    how="inner",
    validate="one_to_one"
)

# Calculate expected savings
data["expected_savings"] = (
    data["p_failure"] * breakdown_cost * effectiveness
    - service_cost
)

# Select vehicles separately for each date
selected_services = []

for date, group in data.groupby("date"):

    # Keep only vehicles with positive expected savings
    profitable = group[group["expected_savings"] > 0]

    # Sort by highest expected savings
    profitable = profitable.sort_values(
        by=["expected_savings", "vehicle_id"],
        ascending=[False, True]
    )

    # Select at most 6 vehicles
    selected = profitable.head(daily_limit)

    for _, vehicle in selected.iterrows():
        selected_services.append({
            "date": date,
            "vehicle_id": vehicle["vehicle_id"]
        })

# Create final output
output = pd.DataFrame(
    selected_services,
    columns=["date", "vehicle_id"]
)

# Save output
output.to_csv("part4_services.csv", index=False)

print("\nPART 4 SERVICES GENERATED")
print(output.head(10))

print("\nTotal vehicles selected:", len(output))

print("\nServices per day:")
print(output.groupby("date").size())

print("\nOutput saved: part4_services.csv")



# Verify daily service limit

check = pd.read_csv("part4_services.csv")

daily_counts = check.groupby("date").size()

print("\nMaximum services on one day:")
print(daily_counts.max() if len(daily_counts) else 0)

print("\nDaily limit:")
print(daily_limit)

assert daily_counts.max() <= daily_limit

print("\nVerification successful!")
