# Backend contract

```python
from src.predict import predict, ModelError
from src.validation import FEATURE_NAMES, ValidationError

try:
    result = predict(features)  # dict: all 30 FEATURE_NAMES -> number
except ValidationError as e:
    ...  # show each message in e.errors
except ModelError as e:
    ...  # show str(e)
```

Result: `{"label": "Malignant" or "Benign", "probability_malignant": 0-1, "probability_benign": 0-1}`

Model file (`models/breast_cancer_rf.joblib`): a RandomForestClassifier fitted on a
DataFrame with these column names, target 0 = malignant and 1 = benign.
