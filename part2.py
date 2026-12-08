## step 1: Load Datasets
import pandas as pd
import numpy as np
history = pd.read_csv("data/history.csv")
upcoming = pd.read_csv("data/upcoming.csv")

# Convert date columns into datetime format

history["date"] = pd.to_datetime(history["date"])
upcoming["date"] = pd.to_datetime(upcoming["date"])

# Check dataset information

print("HISTORY SHAPE:", history.shape)
print("UPCOMING SHAPE:", upcoming.shape)

print("\nHISTORY DATE RANGE:")
print("Earliest:", history["date"].min())
print("Latest:", history["date"].max())

print("\nUPCOMING DATE RANGE:")
print("Earliest:", upcoming["date"].min())
print("Latest:", upcoming["date"].max())

print("\nHISTORY SAMPLE:")
print(history[["vehicle_id", "date"]].head())

print("\nUPCOMING SAMPLE:")
print(upcoming[["vehicle_id", "date"]].head())


## Step 2: Define valid ranges


# STEP 2: DEFINE VALID RANGES

valid_ranges = {
    "age_years": (0, 40),
    "utilisation_pct": (0, 100),
    "motor_temp_c": (-20, 150),
    "vibration_mm_s": (0, 60),
    "error_count": (0, 500)
}

# Convert sensor columns into numeric values

for column in valid_ranges:
    history[column] = pd.to_numeric(
        history[column], errors="coerce"
    )

# Replace invalid values with NaN

for column, (lower, upper) in valid_ranges.items():
    invalid = ~history[column].between(lower, upper)
    history.loc[invalid, column] = np.nan

print("\n========== VALIDATION COMPLETE ==========")

print(history[
    ["motor_temp_c", "vibration_mm_s", "error_count"]
].head(10))


## Step 3: Calculate the last 7-day features


# STEP 3: COMBINE HISTORY AND UPCOMING DATA

all_data = pd.concat(
    [history, upcoming],
    ignore_index=True
)

# Calculate 7-day features for every upcoming row

features = []

for _, upcoming_row in upcoming.iterrows():

    vehicle = upcoming_row["vehicle_id"]
    current_date = upcoming_row["date"]

    start_date = current_date - pd.Timedelta(days=6)

    last_7_days = all_data[
        (all_data["vehicle_id"] == vehicle)
        & (all_data["date"] >= start_date)
        & (all_data["date"] <= current_date)
    ]

    vibration_mean = last_7_days["vibration_mm_s"].mean()
    motor_temp_max = last_7_days["motor_temp_c"].max()
    errors_sum = last_7_days["error_count"].sum(min_count=1)

    features.append({
        "row_id": upcoming_row["row_id"],
        "vibration_mean_7d": round(vibration_mean, 2)
            if pd.notna(vibration_mean) else np.nan,
        "motor_temp_max_7d": round(motor_temp_max, 1)
            if pd.notna(motor_temp_max) else np.nan,
        "errors_sum_7d": errors_sum
    })

features_df = pd.DataFrame(features)

print("\n========== 7-DAY FEATURES ==========")
print(features_df.head(10))

print("\nFEATURE DATA SHAPE:", features_df.shape)


print("HISTORY COLUMNS:")
print(history.columns.tolist())

print("\nMISSING VALUES:")
print(history.isnull().sum())

print("\nTARGET COLUMN:")
print(history["broke_down_next_day"].value_counts())

print("HISTORY COLUMNS:")
print(history.columns.tolist())

print("\nMISSING VALUES:")
print(history.isnull().sum())

print("\nBREAKDOWN COUNTS:")
print(history["broke_down_next_day"].value_counts())

## Next step: Missing value treatment
# STEP 4: HANDLE MISSING VALUES

sensor_columns = [
    "age_years",
    "utilisation_pct",
    "motor_temp_c",
    "vibration_mm_s",
    "error_count"
]

for column in sensor_columns:
    history[column] = history[column].fillna(
        history[column].median()
    )

print("\nMISSING VALUES AFTER TREATMENT:")
print(history.isnull().sum())

# STEP 5: PREPARE TRAINING DATA

target = "broke_down_next_day"

drop_columns = [
    "row_id",
    "vehicle_id",
    "date",
    "off_road_hours_after",
    target
]

X = history.drop(columns=drop_columns)
y = history[target]

print("FEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())

print("\nTARGET COUNTS:")
print(y.value_counts())


## # STEP 6: TRAIN TEST SPLIT

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("TRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

print("\nTRAIN TARGET COUNTS:")
print(y_train.value_counts())

print("\nTEST TARGET COUNTS:")
print(y_test.value_counts())

# STEP 7: TRAIN RANDOM FOREST MODEL

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")

# STEP 8: MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Predict test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
print("ACCURACY:", accuracy_score(y_test, y_pred))

print("PRECISION:", precision_score(y_test, y_pred, zero_division=0))

print("RECALL:", recall_score(y_test, y_pred, zero_division=0))

print("F1 SCORE:", f1_score(y_test, y_pred, zero_division=0))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, zero_division=0))

# STEP 9: CHECK UPCOMING FEATURES

print("UPCOMING COLUMNS:")
print(upcoming.columns.tolist())

print("\nFEATURES DATA:")
print(features_df.head())

print("\nUPCOMING SHAPE:")
print(upcoming.shape)


# STEP 10: HANDLE MISSING VALUES IN UPCOMING DATA

sensor_columns = [
    "age_years",
    "utilisation_pct",
    "motor_temp_c",
    "vibration_mm_s",
    "error_count"
]

for column in sensor_columns:
    upcoming[column] = upcoming[column].fillna(
        history[column].median()
    )

print("\nUPCOMING MISSING VALUES AFTER TREATMENT:")
print(upcoming.isnull().sum())


# STEP 11: CHECK WORKSHOP SLOT VALUES IN HISTORY

print("WORKSHOP SLOT BOOKED COUNTS:")
print(history["workshop_slot_booked"].value_counts(dropna=False))

print("\nWORKSHOP SLOT DATA TYPE:")
print(history["workshop_slot_booked"].dtype)



# STEP 11: PREPARE UPCOMING PREDICTION DATA

upcoming["workshop_slot_booked"] = 0

# Select exactly the same features used during training
X_upcoming = upcoming[X.columns]

print("UPCOMING FEATURE SHAPE:", X_upcoming.shape)

print("\nUPCOMING FEATURE COLUMNS:")
print(X_upcoming.columns.tolist())

print("\nUPCOMING SAMPLE:")
print(X_upcoming.head())



# STEP 12: PREDICT VEHICLE BREAKDOWNS

# Predict breakdown (1) or no breakdown (0)
predictions = model.predict(X_upcoming)

# Get breakdown probabilities
probabilities = model.predict_proba(X_upcoming)[:, 1]

# Create final results
results = upcoming[["row_id", "vehicle_id", "date"]].copy()

results["breakdown_prediction"] = predictions
results["breakdown_probability"] = probabilities.round(4)

# Display prediction counts
print("\n========== PREDICTION RESULTS ==========")

print(results["breakdown_prediction"].value_counts())

# Display first 10 predictions
print("\nFIRST 10 PREDICTIONS:")
print(results.head(10))

# Save results
results.to_csv("breakdown_predictions.csv", index=False)

print("\nPREDICTIONS SAVED SUCCESSFULLY!")
 # SAVE PART 2 FEATURES

features_df.to_csv(
    "part2_features.csv",
    index=False
)

print("PART 2 FEATURES SAVED SUCCESSFULLY!")


part2_check = pd.read_csv("part2_features.csv")

print("SHAPE:", part2_check.shape)
print("\nCOLUMNS:")
print(part2_check.columns.tolist())

print("\nFIRST 10 ROWS:")
print(part2_check.head(10))



