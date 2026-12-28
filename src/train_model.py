
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

from src.data_loader import load_data


def prepare_data():
    # Load the dataset
    X, y, feature_names, target_names = load_data()

    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, feature_names, target_names


def train_model():
    # Prepare the training and testing data
    X_train, X_test, y_train, y_test, feature_names, target_names = prepare_data()

    # Create the Random Forest Classifier
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )

    # Train the model using the training data
    model.fit(X_train, y_train)

    return model, X_test, y_test, feature_names, target_names


def save_model(model):
    # Locate the project root directory
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Create the models directory if it does not exist
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # Define the model file path
    model_path = os.path.join(models_dir, "breast_cancer_rf.joblib")

    # Save the trained model
    joblib.dump(model, model_path)

    print(f"Model saved successfully to: {model_path}")


if __name__ == "__main__":
    model, X_test, y_test, feature_names, target_names = train_model()
    save_model(model)
