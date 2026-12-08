
import pandas as pd
import numpy as np


def add_rolling_features(history, upcoming):

    history = history.copy()
    upcoming = upcoming.copy()

    history["date"] = pd.to_datetime(history["date"])
    upcoming["date"] = pd.to_datetime(upcoming["date"])

    valid_ranges = {
        "age_years": (0, 40),
        "utilisation_pct": (0, 100),
        "motor_temp_c": (-20, 150),
        "vibration_mm_s": (0, 60),
        "error_count": (0, 500)
    }

    # Clean sensor values in both datasets
    for col, (low, high) in valid_ranges.items():

        for df in [history, upcoming]:

            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

            df.loc[
                ~df[col].between(low, high), col
            ] = np.nan

    # Combine historical and upcoming observations
    combined = pd.concat(
        [history, upcoming],
        ignore_index=True
    )

    combined = combined.sort_values(
        ["vehicle_id", "date"]
    )

    results = []

    for _, row in combined.iterrows():

        vehicle = row["vehicle_id"]
        current_date = row["date"]

        start_date = current_date - pd.Timedelta(days=7)

        previous = combined[
            (combined["vehicle_id"] == vehicle)
            & (combined["date"] >= start_date)
            & (combined["date"] < current_date)
        ]

        results.append({
            "row_id": row["row_id"],
            "vibration_mean_7d":
                previous["vibration_mm_s"].mean(),

            "motor_temp_max_7d":
                previous["motor_temp_c"].max(),

            "errors_sum_7d":
                previous["error_count"].sum(min_count=1)
        })

    return pd.DataFrame(results)
