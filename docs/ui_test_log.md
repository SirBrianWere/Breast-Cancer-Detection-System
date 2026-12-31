# UI test log (30 December 2026)

Automated: `pytest` 

Environment: 
Windows, Python 3.15.3, Streamlit 1.69.0, scikit-learn 1.10.0, 24 passed (13 backend, 11 UI)
Linux, Python 3.13, Streamlit 1.69.0, scikit-learn 1.10.0, 24 passed

| Test Case | Expected | Result | Evidence |
| --- | --- | --- | --- |
| Open Home Page | Project summary and disclaimer | Pass | ui_01_home.png |
| Run with empty form | Missing-value errors | Pass | ui_02_missing_values_error.png |
| Load benign sample | 30 of 30 values filled | Pass | ui_03_sample_loaded.png |
| Predict benign sample | Benign | Pass | ui_04_benign_result.png |
| Enter mean radius -5 | Error shown, no result | Pass | ui_05_invalid_value_error.png |
| Predict malignant sample | Malignant | Pass | ui_06_malignant_result.png |
| Predict Hard case (record 385) | Uncertain warning; label mismatch shown | Pass | ui_07_uncertain_result.png |
| Open Model Information | Metrics, matrix, ROC, importance | Pass | ui_08_model_information.png |
| Upload CSV containing text | Rejected, form unchanged | Pass | None |

Screenshots are in `reports/figures/`.
