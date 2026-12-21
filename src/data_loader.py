"""Data loader for the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Owner: Monalisa (Data Lead)

Usage (from project root):
    from src.data_loader import load_data
    X, y, feature_names, target_names = load_data()

Target mapping (unchanged from scikit-learn):
    0 = malignant, 1 = benign
"""
from sklearn.datasets import load_breast_cancer

TARGET_MAPPING = {0: "malignant", 1: "benign"}
EXPECTED_ROWS = 569
EXPECTED_FEATURES = 30


def load_data():
    """Load the dataset and return X, y, feature_names, target_names."""
    data = load_breast_cancer(as_frame=True)

    X = data.data.copy()
    y = data.target.copy()
    feature_names = list(X.columns)
    target_names = [str(name) for name in data.target_names]

    assert X.shape == (EXPECTED_ROWS, EXPECTED_FEATURES), f"Unexpected shape {X.shape}"
    assert len(feature_names) == EXPECTED_FEATURES
    assert target_names == ["malignant", "benign"], f"Unexpected targets {target_names}"
    assert set(y.unique()) == {0, 1}

    return X, y, feature_names, target_names


if __name__ == "__main__":
    X, y, feature_names, target_names = load_data()
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Target names (index = label):", target_names)
    print("Class counts:", y.value_counts().sort_index().to_dict())
    print("First 3 features:", feature_names[:3])
