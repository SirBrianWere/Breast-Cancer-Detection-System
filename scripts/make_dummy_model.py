"""Temporary stand-in until the real model is ready. Do not report its results."""
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

X, y = load_breast_cancer(as_frame=True, return_X_y=True)
model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)

out = Path(__file__).resolve().parents[1] / "models" / "dummy_rf.joblib"
out.parent.mkdir(exist_ok=True)
joblib.dump(model, out)
print(f"Saved {out}")
