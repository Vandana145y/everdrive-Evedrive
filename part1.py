## Step 1 — Clean restart


import pandas as pd
import numpy as np

# STEP 1: LOAD DATASETS

costs = pd.read_csv("data/costs.csv")
history = pd.read_csv("data/history.csv")
upcoming = pd.read_csv("data/upcoming.csv")

print("COSTS SHAPE:", costs.shape)
print("HISTORY SHAPE:", history.shape)
print("UPCOMING SHAPE:", upcoming.shape)



# STEP 2: CHECK MISSING VALUES

print("\n========== MISSING VALUES ==========")
print(history.isnull().sum())

# STEP 3: CHECK INVALID VALUES

valid_ranges = {
    "age_years": (0, 40),
    "utilisation_pct": (0, 100),
    "motor_temp_c": (-20, 150),
    "vibration_mm_s": (0, 60),
    "error_count": (0, 500)
}

print("\n========== INVALID VALUES ==========")

for column, (lower, upper) in valid_ranges.items():
    numeric = pd.to_numeric(history[column], errors="coerce")

    invalid = (
        history[column].notna()
        & (
            numeric.isna()
            | ~numeric.between(lower, upper)
        )
    )

    print(column, ":", invalid.sum())


# Step 3: Calculate median of valid values


# STEP 4: CREATE OFFICIAL PART 1 PROFILE

profile = []

for column, (lower, upper) in valid_ranges.items():

    numeric = pd.to_numeric(history[column], errors="coerce")

    missing = history[column].isna().sum()

    valid = (
        history[column].notna()
        & numeric.notna()
        & numeric.between(lower, upper)
    )

    invalid = (history[column].notna() & ~valid).sum()

    median_value = numeric[valid].median()

    median = (
        f"{median_value:.2f}"
        if pd.notna(median_value)
        else ""
    )

    profile.append({
        "column": column,
        "missing": missing,
        "invalid": invalid,
        "median_of_valid": median
    })

# Create DataFrame
part1_profile = pd.DataFrame(profile)

# Save official output
part1_profile.to_csv("part1_profile.csv", index=False)

print("\n========== PART 1 FINAL PROFILE ==========")
print(part1_profile.to_string(index=False))

print("\nPart 1 CSV created successfully!")
