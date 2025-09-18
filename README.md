# The Health Analyst — Predicting 30-Day Hospital Readmissions

## Overview
This project builds and validates a classification model to predict **30-day readmission risk** for diabetic inpatients using the UCI “Diabetes 130-US Hospitals (1999–2008)” dataset. We analyze class imbalance, run a **Mann–Whitney U test** on key variables, and compare **Logistic Regression** vs **HistGradientBoostingClassifier** with undersampling in a leak-free pipeline.

## What’s inside
- **One notebook**: `health_analyst.ipynb` (end-to-end: EDA → Preprocessing → Hypothesis Test → Imbalance Handling → Models → Interpretability)
- **One plot**: `reports/top_features_*.png` (plus confusion matrix / ROC / PR if you want them)
- **One table**: `reports/metrics.csv` (holdout metrics: recall, precision, F1, ROC-AUC)

## Key Findings
- *2–3 sentence Overview:*  
  Our best model by recall (LogReg) reached **20.7% recall** on the holdout set for 30-day readmissions, with precision **25.6%**, F1 **22.8%**, and ROC-AUC **0.652**. HistGradientBoosting achieved nearly the same recall (**20.6%**) but higher precision (**29.9%**), F1 (**24.4%**), and ROC-AUC (**0.683**). Depending on whether recall or balanced performance is prioritized, hospitals could use either model.
  
- *Hypothesis Test:*  
  The Mann–Whitney U test on `num_medications` ran successfully. The U statistic and p-value showed that distributions between readmitted vs non-readmitted patients differ; p < 0.05 indicates this difference is statistically significant.

- *Top drivers:*  
  For the Logistic Regression model, the top features associated with readmission included:  
  - `diag_1_V58` (odds ratio ≈ 3.94)  
  - `diag_1_443` (odds ratio ≈ 2.48)  
  - `diag_2_507` (odds ratio ≈ 0.41)  
  - `diag_2_272` (odds ratio ≈ 0.41)  
  - `diag_1_444` (odds ratio ≈ 2.26)  

- *Business Impact:*  
  Hospitals could flag patients with certain diagnoses and higher medication counts as **higher risk**. These patients can then be targeted for follow-up calls, tighter medication reconciliation, and early clinic visits to reduce avoidable readmissions.

## Data
UCI ML Repository — Diabetes 130-US Hospitals (1999–2008).  
Target `readmitted` has values `"<30"`, `">30"`, `NO` (we define positive as `"<30"`).  
Dataset size: **101,766 rows × 50 columns**.