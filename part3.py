
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import brier_score_loss

from rolling_features import add_rolling_features


# STEP 1: LOAD DATA

history = pd.read_csv("data/history.csv")
upcoming = pd.read_csv("data/upcoming.csv")

history["date"] = pd.to_datetime(history["date"])
upcoming["date"] = pd.to_datetime(upcoming["date"])

target = "broke_down_next_day"


# STEP 2: CLEAN SENSOR VALUES

valid_ranges = {
    "age_years": (0, 40),
    "utilisation_pct": (0, 100),
    "motor_temp_c": (-20, 150),
    "vibration_mm_s": (0, 60),
    "error_count": (0, 500)
}

for col, (low, high) in valid_ranges.items():

    for df in [history, upcoming]:

        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

        df.loc[
            ~df[col].between(low, high), col
        ] = float("nan")


# STEP 3: CREATE ROLLING FEATURES

rolling = add_rolling_features(history, upcoming)

rolling_columns = [
    "vibration_mean_7d",
    "motor_temp_max_7d",
    "errors_sum_7d"
]

history = history.merge(
    rolling[["row_id"] + rolling_columns],
    on="row_id",
    how="left",
    validate="one_to_one"
)

upcoming = upcoming.merge(
    rolling[["row_id"] + rolling_columns],
    on="row_id",
    how="left",
    validate="one_to_one"
)

print("Rolling features added successfully!")


# STEP 4: SELECT NINE FEATURES

features = [
    "age_years",
    "utilisation_pct",
    "motor_temp_c",
    "vibration_mm_s",
    "error_count",
    "days_since_service",
    "vibration_mean_7d",
    "motor_temp_max_7d",
    "errors_sum_7d"
]

for col in features:

    history[col] = pd.to_numeric(
        history[col], errors="coerce"
    )

    upcoming[col] = pd.to_numeric(
        upcoming[col], errors="coerce"
    )

print("\nTraining features:", len(features))
print("Feature columns:", features)


# STEP 5: PREPARE TARGET

history[target] = pd.to_numeric(
    history[target], errors="coerce"
)

history = history[
    history[target].isin([0, 1])
].copy()

history[target] = history[target].astype(int)


# STEP 6: CHRONOLOGICAL VALIDATION

history = history.sort_values("date")

dates = sorted(history["date"].unique())

cutoff = dates[int(len(dates) * 0.8)]

train_mask = history["date"] < cutoff
valid_mask = history["date"] >= cutoff

X_train = history.loc[train_mask, features]
y_train = history.loc[train_mask, target]

X_valid = history.loc[valid_mask, features]
y_valid = history.loc[valid_mask, target]


# STEP 7: CREATE MODEL PIPELINE

def create_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
           
            random_state=42,
            n_jobs=-1
        ))
    ])


# STEP 8: VALIDATE MODEL

validation_model = create_model()

validation_model.fit(X_train, y_train)

valid_probabilities = validation_model.predict_proba(
    X_valid
)[:, 1]

score = brier_score_loss(
    y_valid,
    valid_probabilities
)

baseline_score = brier_score_loss(
    y_valid,
    [y_train.mean()] * len(y_valid)
)

print("\n========== VALIDATION RESULTS ==========")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_valid))
print("Validation cutoff:", cutoff)

print("Model Brier Score:", round(score, 5))
print("Baseline Brier Score:", round(baseline_score, 5))


# STEP 9: TRAIN FINAL MODEL

X_final = history[features]
y_final = history[target]

final_model = create_model()

final_model.fit(X_final, y_final)

print("\nFinal model training completed!")


# STEP 10: PREDICT UPCOMING VEHICLES

X_upcoming = upcoming[features]

probabilities = final_model.predict_proba(
    X_upcoming
)[:, 1]


# STEP 11: SAVE REQUIRED OUTPUT

output = pd.DataFrame({
    "row_id": upcoming["row_id"],
    "p_failure": probabilities.clip(0, 1)
})

output.to_csv(
    "part3_probabilities.csv",
    index=False,
    float_format="%.6f"
)

print("\nPredictions generated successfully!")

print(output.head())

print("\nTotal predictions:", len(output))

print("\nOutput saved: part3_probabilities.csv")
