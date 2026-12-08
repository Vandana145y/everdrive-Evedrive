\# AI Usage Disclosure



\## 1. AI Tools Used



ChatGPT was used as an assistant during project development.



\## 2. How AI Was Used



AI assistance was used for:



\- Understanding the project requirements.

\- Learning Python, Pandas, and Scikit-learn concepts.

\- Understanding data cleaning and missing-value handling.

\- Developing seven-day rolling features.

\- Understanding Random Forest classification.

\- Implementing chronological validation.

\- Debugging Python errors.

\- Preparing project documentation.



\## 3. AI-Generated Suggestions Reviewed



AI suggestions were reviewed and tested by running the project and checking the generated output files.



The final pipeline was executed successfully using the Make command.



\## 4. One AI Mistake Identified



An initial model suggestion used `class\_weight="balanced"` to handle the imbalanced target.



After testing, the model Brier score was 0.10463, which was worse than the baseline score of 0.02678.



I identified that this setting produced poor probability predictions for this task and removed it.



The updated model achieved a Brier score of 0.02599, slightly better than the baseline.



\## 5. Human Verification



I ran the complete pipeline and verified:



\- All four required CSV files were generated.

\- Output column names matched the requirements.

\- Prediction output contained 2,520 rows.

\- Service selection respected the daily limit.

\- The Make command completed successfully.



\## 6. Responsibility



AI was used for learning and development assistance. I reviewed the code, executed the project, checked outputs, and evaluated the model results.



I understand that AI-generated code must be tested and verified before use.

