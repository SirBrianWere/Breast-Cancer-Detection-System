# Dataset Source, Target Mapping and Limitations

## Dataset Source
This project uses the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, created by
Dr. William H. Wolberg, W. Nick Street and Olvi L. Mangasarian at the University of
Wisconsin and donated to the UCI Machine Learning Repository (1995). It is bundled with
scikit-learn and loaded with `load_breast_cancer(as_frame=True)`, so no external download
is needed. It contains 569 samples and 30 numeric predictors computed from digitized
images of fine-needle aspirate (FNA) of breast masses. Ten characteristics of each cell
nucleus (radius, texture, perimeter, area, smoothness, compactness, concavity, concave
points, symmetry, fractal dimension) are summarised as the Mean, Standard Error and
Worst (largest) value, giving 10 x 3 = 30 features.

## Target Mapping
The target is the diagnosis of each sample, encoded exactly as in scikit-learn:

| Label | Class | Count | Share |
|---|---|---|---|
| 0 | Malignant | 212 | 37.3% |
| 1 | Benign | 357 | 62.7% |

Note that the positive label (1) denotes *benign*, which is the opposite of the usual
medical convention. All team modules (training, evaluation, prediction and the Streamlit
UI) use this mapping unchanged, and recall/precision for the malignant class must be
interpreted with this in mind.

## Data Quality
The dataset has no missing values and no duplicate rows. All predictors are numeric.
Some features (e.g. concavity-related ones) contain genuine zeros, which were left
unaltered. No rows were removed, imputed or modified.

## Limitations
- **Small sample size:** only 569 records, so results may not generalise widely.
- **Single-source data:** collected at one institution (University of Wisconsin Hospitals,
  Madison), which may not represent other populations, imaging equipment or labs.
- **Class imbalance:** about 63% benign versus 37% malignant; accuracy alone can be misleading.
- **Derived features:** the model uses numeric measurements computed from images, not
  the raw images, and is limited by the quality of that image analysis.
- **Multicollinearity:** many features are strongly correlated (e.g. radius, perimeter
  and area), which can complicate feature-importance interpretation.
- **Not for clinical use:** this is an educational project and must not replace
  professional medical diagnosis.
