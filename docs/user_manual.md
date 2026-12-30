# User manual and demo script

For academic demonstration only. The app is not a medical device.

## Start the app
From the project folder, with Python 3.12 or newer:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run app.py

## Pages
- **Home / About:** the project, dataset, model and limitations.
- **Prediction:** enter a record and get the predicted class.
- **Model Information:** test results, confusion matrix, ROC curve and important features.

## Making a prediction
1. Load a sample, upload a CSV (use the template on the page) or type all 30 values
   across the **Mean**, **Standard Error** and **Worst** tabs.
2. Select **Run prediction**.
3. Read the class and the two model scores. A yellow note means the result is uncertain
   (top score below 70%) or a value is outside the training range.

## Demo walkthrough (3 to 5 minutes)
| Time | Show | Say |
| --- | --- | --- |
| 0:00 | Home | The problem, the dataset (569 records, 30 features), one Random Forest, not for clinical use. |
| 0:40 | Prediction, empty form, Run | Missing values are rejected before reaching the model. |
| 1:00 | Typical benign sample, Run | The class and model scores. A score is not a chance of cancer. |
| 1:30 | Set Mean radius to -5, Run | Impossible values are rejected with a clear message. |
| 1:50 | Typical malignant sample, Run | Compare with typical values; download the result. |
| 2:30 | Hard case sample, Run | The model misses this malignant record. It is flagged as uncertain. |
| 3:10 | Model Information | Recall 92.9%: 3 of 42 malignant test records missed; 4 benign flagged as malignant. |
| 4:00 | Model Information, chart | Important features, and that importance does not show cause. |

## Likely questions
- **Why is recall important?** A false negative is a missed cancer.
- **Why is precision different from the training script's output?** The app treats malignant
  as the positive class; `evaluate_model.py` prints the average of both classes.
- **Why does Model Information not read a metrics file?** It scores the saved model on the
  same seed-42 test split, so the numbers match the model being served.
