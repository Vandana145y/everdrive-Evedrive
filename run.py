
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import brier_score_loss

from rolling_features import add_rolling_features


VALID_RANGES = {
    "age_years": (0, 40),
    "utilisation_pct": (0, 100),
    "motor_temp_c": (-20, 150),
    "vibration_mm_s": (0, 60),
    "error_count": (0, 500),
}

ROLLING_COLUMNS = [
    "vibration_mean_7d",
    "motor_temp_max_7d",
    "errors_sum_7d",
]

FEATURES = [
    "age_years",
    "utilisation_pct",
    "motor_temp_c",
    "vibration_mm_s",
    "error_count",
    "days_since_service",
    "vibration_mean_7d",
    "motor_temp_max_7d",
    "errors_sum_7d",
]


def clean_sensor_values(df):
    df = df.copy()

    for column, (lower, upper) in VALID_RANGES.items():
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )
        df.loc[
            ~df[column].between(lower, upper), column
        ] = np.nan

    return df


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")

    history_original = pd.read_csv(data_dir / "history.csv")
    upcoming_original = pd.read_csv(data_dir / "upcoming.csv")
    costs = pd.read_csv(data_dir / "costs.csv")

    print("History:", history_original.shape)
    print("Upcoming:", upcoming_original.shape)

    # PART 1: DATA PROFILE

    print("\nPART 1: DATA PROFILE")

    profile = []

    for column, (lower, upper) in VALID_RANGES.items():
        original = history_original[column]
        numeric = pd.to_numeric(original, errors="coerce")

        missing = original.isna().sum()

        valid = (
            original.notna()
            & numeric.notna()
            & numeric.between(lower, upper)
        )

        invalid = (original.notna() & ~valid).sum()

        median_value = numeric[valid].median()

        median = (
            f"{median_value:.2f}"
            if pd.notna(median_value)
            else ""
        )

        profile.append({
            "column": column,
            "missing": int(missing),
            "invalid": int(invalid),
            "median_of_valid": median,
        })

    part1_profile = pd.DataFrame(profile)

    part1_profile.to_csv(
        out_dir / "part1_profile.csv",
        index=False,
    )

    print(part1_profile.to_string(index=False))

    # PREPARE DATA

    history = history_original.copy()
    upcoming = upcoming_original.copy()

    history["date"] = pd.to_datetime(history["date"])
    upcoming["date"] = pd.to_datetime(upcoming["date"])

    history = clean_sensor_values(history)
    upcoming = clean_sensor_values(upcoming)

    # PART 2: ROLLING FEATURES

    print("\nPART 2: CREATING ROLLING FEATURES")

    rolling = add_rolling_features(history, upcoming)

    history = history.merge(
        rolling[["row_id"] + ROLLING_COLUMNS],
        on="row_id",
        how="left",
        validate="one_to_one",
    )

    upcoming = upcoming.merge(
        rolling[["row_id"] + ROLLING_COLUMNS],
        on="row_id",
        how="left",
        validate="one_to_one",
    )

    part2_features = upcoming[
        ["row_id"] + ROLLING_COLUMNS
    ].copy()

    part2_features.to_csv(
        out_dir / "part2_features.csv",
        index=False,
    )

    print("Rolling features saved:", len(part2_features))

    # PART 3: BREAKDOWN PROBABILITY MODEL

    print("\nPART 3: TRAINING PREDICTION MODEL")

    for column in FEATURES:
        history[column] = pd.to_numeric(
            history[column], errors="coerce"
        )
        upcoming[column] = pd.to_numeric(
            upcoming[column], errors="coerce"
        )

    target = "broke_down_next_day"

    history[target] = pd.to_numeric(
        history[target], errors="coerce"
    )

    history = history[
        history[target].isin([0, 1])
    ].copy()

    history[target] = history[target].astype(int)

    history = history.sort_values("date")

    dates = sorted(history["date"].unique())

    cutoff = dates[int(len(dates) * 0.8)]

    train_mask = history["date"] < cutoff
    valid_mask = history["date"] >= cutoff

    X_train = history.loc[train_mask, FEATURES]
    y_train = history.loc[train_mask, target]

    X_valid = history.loc[valid_mask, FEATURES]
    y_valid = history.loc[valid_mask, target]

    if len(X_train) == 0 or len(X_valid) == 0:
        raise ValueError("Not enough data for chronological validation.")

    validation_model = create_model()
    validation_model.fit(X_train, y_train)

    valid_probabilities = validation_model.predict_proba(
        X_valid
    )[:, 1]

    score = brier_score_loss(
        y_valid, valid_probabilities
    )

    baseline_score = brier_score_loss(
        y_valid, [y_train.mean()] * len(y_valid)
    )

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_valid))
    print("Validation cutoff:", cutoff)
    print("Model Brier Score:", round(score, 5))
    print("Baseline Brier Score:", round(baseline_score, 5))

    final_model = create_model()

    final_model.fit(
        history[FEATURES],
        history[target],
    )

    probabilities = final_model.predict_proba(
        upcoming[FEATURES]
    )[:, 1]

    part3_probabilities = pd.DataFrame({
        "row_id": upcoming["row_id"],
        "p_failure": np.clip(probabilities, 0, 1),
    })

    part3_probabilities.to_csv(
        out_dir / "part3_probabilities.csv",
        index=False,
        float_format="%.6f",
    )

    print("Predictions generated:", len(part3_probabilities))

    # PART 4: SERVICE SELECTION

    print("\nPART 4: SELECTING VEHICLES FOR SERVICE")

    cost_values = dict(zip(costs["item"], costs["cost"]))

    roadside_cost = float(cost_values["roadside_breakdown"])
    planned_cost = float(cost_values["planned_service"])
    effectiveness = float(
        cost_values["service_effectiveness_pct"]
    ) / 100

    daily_limit = int(cost_values["services_per_day"])

    service_data = upcoming[
        ["row_id", "date", "vehicle_id"]
    ].merge(
        part3_probabilities,
        on="row_id",
        how="inner",
        validate="one_to_one",
    )

    service_data["expected_savings"] = (
        service_data["p_failure"] * roadside_cost * effectiveness
        - planned_cost
    )

    selected = []

    for date, daily_data in service_data.groupby("date"):

        daily_data = daily_data[
            daily_data["expected_savings"] > 0
        ]

        daily_data = daily_data.sort_values(
            ["expected_savings", "vehicle_id"],
            ascending=[False, True],
        )

        selected.append(daily_data.head(daily_limit))

    if selected:
        services = pd.concat(selected, ignore_index=True)
    else:
        services = pd.DataFrame(
            columns=["date", "vehicle_id"]
        )

    part4_services = services[
        ["date", "vehicle_id"]
    ].copy()

    part4_services["date"] = (
        pd.to_datetime(part4_services["date"]).dt.strftime("%Y-%m-%d")
    )

    part4_services.to_csv(
        out_dir / "part4_services.csv",
        index=False,
    )

    print("Selected services:", len(part4_services))

    # FINAL SUMMARY

    print("\n========== PIPELINE COMPLETED ==========")

    for filename in [
        "part1_profile.csv",
        "part2_features.csv",
        "part3_probabilities.csv",
        "part4_services.csv",
    ]:
        path = out_dir / filename
        print(filename, "created:", path.exists())

    print("\nOutput folder:", out_dir)


if __name__ == "__main__":
    main()
