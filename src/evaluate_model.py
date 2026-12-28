
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from sklearn.model_selection import train_test_split
import joblib
import os

from src.data_loader import load_data


def load_model_and_test_data():
    # Load the original dataset
    X, y, feature_names, target_names = load_data()

    # Recreate the same training and testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Locate the saved model
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(
        project_dir,
        "models",
        "breast_cancer_rf.joblib"
    )

    # Load the trained model
    model = joblib.load(model_path)

    return model, X_test, y_test, target_names


def evaluate_model():
    # Load the trained model and testing data
    model, X_test, y_test, target_names = load_model_and_test_data()

    # Generate predictions
    y_pred = model.predict(X_test)

    # Generate predicted probabilities
    y_prob = model.predict_proba(X_test)

    # Calculate existing evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro")
    recall = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    # Calculate malignant-class specificity
    true_malignant = cm[0, 0]
    false_negative = cm[0, 1]
    false_positive = cm[1, 0]
    true_benign = cm[1, 1]

    specificity = true_benign / (true_benign + false_positive)

    # Calculate ROC-AUC using malignant as the positive class
    malignant_actual = (y_test == 0).astype(int)
    malignant_probability = y_prob[:, 0]

    roc_auc = roc_auc_score(
        malignant_actual,
        malignant_probability
    )

    # Generate classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=target_names,
        zero_division=0
    )

    return (
        accuracy,
        precision,
        recall,
        f1,
        specificity,
        roc_auc,
        cm,
        report
    )


if __name__ == "__main__":
    results = evaluate_model()

    (
        accuracy,
        precision,
        recall,
        f1,
        specificity,
        roc_auc,
        cm,
        report
    ) = results

    print("\nMODEL EVALUATION RESULTS")
    print("------------------------")

    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"F1-score:     {f1:.4f}")
    print(f"Specificity:  {specificity:.4f}")
    print(f"ROC-AUC:      {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)
