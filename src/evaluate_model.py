
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

from sklearn.model_selection import train_test_split

import joblib
import os
import matplotlib.pyplot as plt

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


def generate_visualizations(cm, malignant_actual,
                            malignant_probability, roc_auc):
    # Locate the project root directory
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Create the figures directory if it does not exist
    figures_dir = os.path.join(
        project_dir,
        "reports",
        "figures"
    )

    os.makedirs(figures_dir, exist_ok=True)

    # --------------------------------
    # 1. Generate Confusion Matrix
    # --------------------------------

    plt.figure(figsize=(8, 6))

    plt.imshow(cm, interpolation="nearest", cmap="Blues")

    plt.title("Random Forest Confusion Matrix")
    plt.colorbar()

    classes = ["Malignant", "Benign"]

    tick_marks = range(len(classes))

    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    plt.xlabel("Predicted Diagnosis")
    plt.ylabel("Actual Diagnosis")

    # Add values inside the confusion matrix
    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=14
            )

    plt.tight_layout()

    confusion_path = os.path.join(
        figures_dir,
        "confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------
    # 2. Generate ROC Curve
    # --------------------------------

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        malignant_actual,
        malignant_probability
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"Random Forest (AUC = {roc_auc:.4f})",
        linewidth=2
    )

    # Add reference diagonal
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    roc_path = os.path.join(
        figures_dir,
        "roc_curve.png"
    )

    plt.savefig(
        roc_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nVISUALIZATIONS GENERATED")
    print("------------------------")
    print(f"Confusion matrix: {confusion_path}")
    print(f"ROC curve:        {roc_path}")


def evaluate_model():
    # Load the trained model and testing data
    model, X_test, y_test, target_names = load_model_and_test_data()

    # Generate predictions
    y_pred = model.predict(X_test)

    # Generate predicted probabilities
    y_prob = model.predict_proba(X_test)

    # Calculate existing evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro"
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro"
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    # Generate confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    # Calculate benign-class specificity
    true_benign = cm[1, 1]
    false_positive = cm[1, 0]

    specificity = true_benign / (true_benign + false_positive)

    # Treat malignant (label 0) as the positive class for ROC-AUC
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

    # Generate and save evaluation visualizations
    generate_visualizations(
        cm,
        malignant_actual,
        malignant_probability,
        roc_auc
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
