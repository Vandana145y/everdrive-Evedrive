\# Technical Notes – Before It Breaks



\## 1. Data Quality



The following sensor columns were checked:



\- age\_years

\- utilisation\_pct

\- motor\_temp\_c

\- vibration\_mm\_s

\- error\_count



Invalid values were identified using reasonable permitted ranges. Invalid and missing sensor values were converted to missing values.



The model uses median imputation to handle missing feature values.



\## 2. Feature Engineering



Three rolling features were created:



\- vibration\_mean\_7d: Mean vibration during the previous seven calendar days.

\- motor\_temp\_max\_7d: Maximum motor temperature during the previous seven calendar days.

\- errors\_sum\_7d: Total error count during the previous seven calendar days.



The current day's sensor readings are excluded from the rolling calculation to avoid using same-day information.



\## 3. Columns Not Used



The target column `broke\_down\_next\_day` is used only as the training label. It is not used as a prediction feature.



The `row\_id`, `vehicle\_id`, and `date` columns are used for identification, joining, ordering, and service selection rather than as direct model features.



The model uses nine features:



1\. age\_years

2\. utilisation\_pct

3\. motor\_temp\_c

4\. vibration\_mm\_s

5\. error\_count

6\. days\_since\_service

7\. vibration\_mean\_7d

8\. motor\_temp\_max\_7d

9\. errors\_sum\_7d



\## 4. Validation Strategy



A chronological split was used instead of a random split.



\- Training rows: 14,400

\- Validation rows: 3,600

\- Validation cutoff: 1 May 2026



A random split could mix earlier and later observations. This can hide the difficulty of predicting future data using past data.



\## 5. Model Evaluation



The model uses Random Forest with median imputation.



| Metric | Score |

|---|---:|

| Model Brier Score | 0.02599 |

| Baseline Brier Score | 0.02678 |



A lower Brier score is better. The model is only slightly better than the baseline, so its performance should not be overstated.



6\. Calibration and Monitoring



Prediction probabilities should be monitored over time.



Monitoring should include:



Brier score on newly labelled data.



Calibration plots comparing predicted and actual breakdown rates.



Breakdown rate and prediction distribution.



Missing values and invalid sensor values.



Changes in sensor data distributions.



Retraining should be considered if the Brier score becomes consistently worse than the baseline, calibration deteriorates, or significant data drift occurs.



7\. Service Selection



Expected savings are calculated as:



Expected savings = Probability of breakdown × Roadside breakdown cost × Service effectiveness − Planned service cost.



Only vehicles with positive expected savings are considered.



The daily service limit is six vehicles.



Vehicles are ranked by expected savings, from highest to lowest.



8\. Production Architecture



For a nightly production system handling 400,000 vehicles:



Collect vehicle sensor data.



Validate and clean incoming data.



Generate rolling features.



Load the approved model.



Generate breakdown probabilities.



Rank vehicles for planned servicing.



Save predictions and service recommendations.



Monitor execution and model performance.



Failure Handling



Validate input files before processing.



Log errors and processing times.



Retry temporary data or network failures.



Avoid publishing incomplete output files.



Keep the previous successful output if a new run fails.



Alert the operations team when retries fail.



Runtime Planning



The pipeline should be benchmarked at the full 400,000-vehicle scale. Processing time should be measured separately for data loading, cleaning, feature engineering, prediction, service selection, and output writing.



Do not assume that the current small-dataset runtime will remain the same at production scale.



9\. Limitations



The current model has only a small improvement over the baseline. More historical data, additional feature engineering, and production monitoring are needed before relying on its predictions for real-world servicing decisions.

