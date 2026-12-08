\# Before It Breaks – Vehicle Breakdown Prediction



\## 1. Project Overview



This project predicts the probability of a vehicle breakdown on the next day using historical vehicle sensor data.



The objective is to identify high-risk vehicles and select vehicles for planned servicing within a daily service capacity.



\## 2. Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Random Forest

\- Git

\- GNU Make



\## 3. Project Structure



```text

everdrive-Evedrive/

│

├── data/

│   ├── history.csv

│   ├── upcoming.csv

│   └── costs.csv

│

├── out/

│   ├── part1\_profile.csv

│   ├── part2\_features.csv

│   ├── part3\_probabilities.csv

│   └── part4\_services.csv

│

├── run.py

├── rolling\_features.py

├── part1.py

├── part2.py

├── part3.py

├── part4.py

├── requirements.txt

├── Makefile

├── README.md

├── NOTES.md

└── AI\_USAGE.md

```



\## 4. How to Run



Install the required dependencies:



```bash

pip install -r requirements.txt

```



Run the complete pipeline:



```bash

make run DATA=./data OUT=./out

```



The pipeline reads the input CSV files and generates all four required output files in the `out` folder.



\## 5. Project Workflow



\### Part 1 – Data Profiling

\- Identifies missing values.

\- Identifies invalid sensor values.

\- Calculates the median of valid values.



\### Part 2 – Rolling Features

Creates three features using the previous seven calendar days:

\- vibration\_mean\_7d

\- motor\_temp\_max\_7d

\- errors\_sum\_7d



\### Part 3 – Breakdown Prediction

\- Uses a Random Forest classifier.

\- Handles missing feature values using median


Uses chronological validation.

Predicts next-day breakdown probabilities.

Part 4 – Service Selection

Calculates expected savings from planned servicing.

Selects vehicles with positive expected savings.

Respects the daily service capacity.

6. Model Validation

Metric

Score

Model Brier Score

0.02599

Baseline Brier Score

0.02678

The model performs slightly better than the baseline on the chronological validation dataset.

7. Output Files

File

Description

part1_profile.csv

Data quality profile

part2_features.csv

Seven-day rolling features

part3_probabilities.csv

Breakdown probabilities

part4_services.csv

Selected vehicles for servicing

8. Limitations

The model is trained on the supplied historical dataset.

Prediction quality depends on data quality and representativeness.

The validation improvement over the baseline is small.

Further monitoring and validation are needed before production deployment.

9. Future Improvements

Monitor prediction quality and calibration.

Retrain the model when performance degrades.

Improve feature engineering.

Optimize the pipeline for large-scale nightly scoring.

