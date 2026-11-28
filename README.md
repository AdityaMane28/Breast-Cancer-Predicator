# Breast Cancer Diagnosis (Benign vs Malignant) with PCA, SVM and Logistic Regression

An end-to-end machine learning pipeline that classifies breast masses as benign or malignant from fine-needle-aspirate (FNA) biopsy measurements in the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. It analyses nuclear features (radius, texture, perimeter, area, smoothness, compactness, concavity and more), applies Principal Component Analysis (PCA), compares Logistic Regression and SVM with and without PCA, and tunes the decision threshold for **high recall**, so that cancers are not missed.

> **Key result:** on the held-out test set the selected model reaches recall 0.976 (1 of 42 malignant cases missed) at the high-recall threshold, with 5 false alarms among 72 benign patients. With only 42 malignant test cases, the 95% confidence interval for recall is wide (0.874 to 0.999). See [Results](#results).

## Contents

- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Disclaimer](#disclaimer)
- [Data citation](#data-citation)

## Dataset

Wisconsin Diagnostic Breast Cancer (WDBC), donated to the UCI Machine Learning Repository in 1995.

- 569 patients: 357 benign, 212 malignant (37.3% malignant)
- 30 real-valued features, no missing values
- Ten nuclear characteristics, each summarised as **mean**, **standard error** and **worst** (mean of the three largest values): radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
- `wdbc.data` has no header; column order is ID, diagnosis, then the 30 features (see `wdbc.names`)

The data files are not included in this repository. Place `wdbc.data` (and optionally `wdbc.names`) in the project folder, next to the notebook.

## Pipeline

1. **Setup and configuration:** seeds, target recall (0.98), split size.
2. **Load and quality checks:** missing values, duplicates, class balance, summary statistics.
3. **Exploratory analysis:** class distributions of the seven key features, single-feature separability (AUC, Cohen's d), and a correlation heatmap that shows heavy multicollinearity.
4. **Stratified 80/20 split:** 455 training and 114 test patients. The test set is not used until the final evaluation, and scaling and PCA sit inside the pipelines, so they are fitted on training folds only.
5. **PCA analysis:** scree plot, cumulative variance, 2-D projection and component loadings. Ten components keep 95% of the variance (from 30).
6. **Model comparison:** Logistic Regression and RBF-kernel SVM, each with and without PCA, using 10-fold stratified cross-validation repeated 3 times.
7. **Hyperparameter tuning:** grid search that maximises F2 (a score that weights recall twice as much as precision), over `C`, `class_weight`, `gamma` and the number of PCA components.
8. **Nested cross-validation:** an unbiased comparison of the four tuned model families.
9. **Threshold selection for high recall:** the decision threshold is chosen on out-of-fold training scores so that at least 98% of malignant cases are caught.
10. **Held-out test evaluation:** confusion matrices, ROC and precision-recall curves, exact confidence intervals, and error analysis of the misclassified patients.
11. **Interpretability and decision support:** Logistic Regression coefficients, permutation importance, a three-tier triage function (HIGH / REVIEW / LOW) and model export with `joblib`.

## Project structure

```
breast-cancer-classification/
├── README.md
├── requirements.txt
├── wdbc.data                               # you provide this (not committed)
├── wdbc.names                              # optional, dataset description
├── breast_cancer_pipeline.ipynb            # notebook with saved outputs
├── breast_cancer_pipeline.html             # same notebook, readable in a browser
├── breast_cancer_pipeline.py               # notebook source in "# %%" cell format
└── artifacts/                              # created when you run the notebook (saved model)
```

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/breast-cancer-classification.git
cd breast-cancer-classification

# 2. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Add the data file
#    copy wdbc.data into this folder

# 4. Run the notebook
jupyter notebook breast_cancer_pipeline.ipynb
```

Use **Kernel > Restart & Run All**. Cells depend on earlier cells, so run them in order. The full run takes a few minutes, mostly in the nested cross-validation cell.

The `.py` file is the same code in cell format (`# %%`) for VS Code or Spyder. It calls `display()`, so run it in an IPython environment, or add `from IPython.display import display` at the top when running as a plain script.

## Results

Test set: 114 patients (42 malignant, 72 benign). Selected model: **Logistic Regression + PCA (10 components)**.

| Setting | Missed cancers | False alarms | Recall | Specificity | Precision | ROC AUC |
|---|---|---|---|---|---|---|
| Default threshold | 2 of 42 | 0 of 72 | 0.952 | 1.000 | 1.000 | 0.998 |
| High-recall threshold | 1 of 42 | 5 of 72 | 0.976 | 0.931 | 0.891 | 0.998 |

Nested cross-validation (training set) for the four tuned families:

| Model | Recall | F2 | ROC AUC |
|---|---|---|---|
| Logistic Regression + PCA | 0.9588 | 0.9593 | 0.9940 |
| Logistic Regression | 0.9559 | 0.9575 | 0.9946 |
| SVM (RBF) + PCA | 0.9529 | 0.9551 | 0.9951 |
| SVM (RBF) | 0.9471 | 0.9519 | 0.9944 |

What this shows:

- The four model families differ by less than 0.01 in F2 and share the same weakest fold, so the choice between them is not statistically meaningful. Simplicity and explainability can reasonably decide.
- PCA costs essentially nothing in accuracy here, but the plain Logistic Regression on the original features is easier to explain to clinicians.
- The single missed cancer at the high-recall threshold is a small malignant mass whose score lies deep on the benign side, so lowering the threshold further would not have caught it.
- With 42 malignant test cases, one extra miss changes recall by 2.4 percentage points. The cross-validated results are the more stable evidence.

## Design decisions

- **Malignant is the positive class.** Recall (sensitivity) is the share of cancers caught, and a false negative is a missed cancer.
- **F2 for tuning, not recall alone.** Maximising recall alone is degenerate (flagging everyone gives recall 1.0). F2 rewards recall while still penalising false alarms.
- **Threshold chosen on training data only.** The high-recall threshold comes from out-of-fold training scores, so the test result is an honest estimate.
- **Three-tier triage output.** `HIGH` (score at or above 0), `REVIEW` (between the high-recall threshold and 0, flagged for clinician review) and `LOW` (below the high-recall threshold).
- **No leakage.** Scaling and PCA are fitted inside each training fold.

## Limitations

- A single-institution dataset from 1995, with image-derived FNA features only. Performance on other populations, scanners or imaging protocols is unknown.
- Small sample (569 patients), so estimates have wide uncertainty.
- Lowering the threshold to catch more cancers increases false positives, each of which means extra follow-up. The threshold is a clinical decision, not only a statistical one.
- No external or prospective validation.

## Disclaimer

This is a decision-support prototype for study and education. It is not a medical device and must not replace pathologist review or clinical judgement. It would need external and prospective validation before any clinical use.

## Data citation

W.H. Wolberg, W.N. Street and O.L. Mangasarian. *Machine learning techniques to diagnose breast cancer from fine-needle aspirates.* Cancer Letters 77 (1994) 163-171.

W.N. Street, W.H. Wolberg and O.L. Mangasarian. *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE 1993 International Symposium on Electronic Imaging, volume 1905, pages 861-870.

Dataset: Wisconsin Diagnostic Breast Cancer (WDBC), UCI Machine Learning Repository.

## License

Add a license of your choice (for example MIT) before publishing. Check the terms of the dataset you use before redistributing it.
