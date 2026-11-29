# Breast Cancer Detection System (Random Forest Classifier)

An educational machine learning and Streamlit web application for the University of Nairobi **AI Programming** group project, built around the **Wisconsin Diagnostic Breast Cancer** dataset and a single **Random Forest Classifier** (`RandomForestClassifier` in `scikit-learn`).

> **Disclaimer:** This project is for academic demonstration and learning purposes only. It is not a medical device and must not be used for clinical diagnosis, screening, or personal medical risk assessment.

---

## Team & Responsibilities

* **Brian:** Repository coordination, integration, clean-terminal launch verification, defect tracking, and final packaging
* **Monalisa:** Dataset loading (`src/data_loader.py`), feature/target verification, data dictionary, quality checks, and EDA visuals
* **Kerry:** Stratified train/test split, single `RandomForestClassifier` training (`src/train_model.py`), evaluation metrics/confusion matrix, and `models/breast_cancer_rf.joblib` artifact
* **Agaw:** Input validation (`src/validation.py`), model loading and prediction interface (`src/predict.py`), and backend tests
* **Elsie:** Streamlit user interface (`app.py` and multipage views), sample-record demo input, disclaimers, and UI screenshots

---

## Project Structure

```text
breast-cancer-detection/
├── data/               # Dataset notes, data dictionary, and local data files (if any)
├── docs/               # Project notes, feature/label contract, and integration logs
├── models/             # Saved Random Forest model artifact (breast_cancer_rf.joblib)
├── pages/              # Additional Streamlit page modules (if used)
├── reports/
│   └── figures/        # Charts, confusion matrices, and UI screenshots
├── src/                # Data loader, training/evaluation, validation, and prediction modules
├── tests/              # Unit and integration tests
├── .gitignore          # Ignored files, environments, caches, and local secrets
├── app.py              # Main Streamlit application entry point
├── README.md           # Setup and launch instructions
└── requirements.txt    # Python dependencies
```

---

## Environment Setup (Windows PowerShell)

1. Ensure **Python 3.11 or 3.12** is installed and added to `PATH`:
   ```powershell
   py --version
   py -m pip --version
   ```

2. Clone the repository and enter the project folder:
   ```powershell
   git clone <your-repository-url>
   cd breast-cancer-detection
   ```

3. Create and activate the virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks `.ps1` activation, run `.venv\Scripts\activate.bat` in Command Prompt instead.)*

4. Upgrade `pip` and install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Running Tests & Launching the App

* **Run backend/unit tests:**
  ```powershell
  pytest
  ```

* **Launch the Streamlit application:**
  ```powershell
  streamlit run app.py
  ```

---

## Project Rules

* Use **one** fitted `RandomForestClassifier` (do not add competing classifiers or multi-algorithm ensembles).
* Keep the **30 feature names**, **exact feature order**, and **dataset target label mapping** consistent across data loading, training, validation, prediction, and the UI.
* Never commit virtual environments (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`), credentials, or sensitive personal files.