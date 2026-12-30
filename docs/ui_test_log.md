# UI test log (30 December 2026)

Automated: `pytest` ran 24 tests (13 backend, 11 UI); all passed.
Environment: Windows, Python 3.15.3, Streamlit 1.69.0, scikit-learn 1.10.0.
Not yet tested: Linux and a CSV upload clicked through in a browser.

| Check | Expected | Result | Screenshot |
| --- | --- | --- | --- |
| Home page loads | Project summary and disclaimer | Pass | ui_01_home.png |
| Run with empty form | Missing-value errors | Pass | ui_02_missing_values_error.png |
| Load benign sample | 30 of 30 values filled | Pass | ui_03_sample_loaded.png |
| Predict benign sample | Benign | Pass | ui_04_benign_result.png |
| Negative mean radius | Error shown, no result | Pass | ui_05_invalid_value_error.png |
| Predict malignant sample | Malignant | Pass | ui_06_malignant_result.png |
| Hard case (record 385) | Uncertain note; label mismatch shown | Pass | ui_07_uncertain_result.png |
| Model Information | Metrics, matrix, ROC, importance | Pass | ui_08_model_information.png |

Screenshots are in `reports/figures/`.
