# Checklist Item 3 (Scaling) — Counterexample with Scale-Sensitive Models

XGBoost is almost unaffected by feature scaling (see `notes/checklist_counterexamples.md`). This experiment repeats the scaling counterexample with SVM (RBF kernel, scikit-learn defaults) and logistic regression, two of the six models used in the original paper, which are sensitive to feature scale. XGBoost is kept for reference.

Everything else follows the 80/20 baseline (SMOTE on training data only, seed 42).

| Scenario | Meaning |
|---|---|
| A | Own scaling, training data only (correct) |
| B | No scaling |
| C | Other scaling method, training data only |
| D | Own scaling fit on all rows (leakage) |

PDR's own scaling is [-1, 1] (paper description); PNR's own scaling is standardisation (public notebook).

## 1. Mean accuracy over the 10 sport pairs (%)

| Model | Protocol | A (correct) | B no scaling | C other method | D leakage | Largest single-pair Δ vs A |
|---|---|---|---|---|---|---|
| SVM | PDR | 85.00 | 78.19 (-6.81) | 87.08 (+2.08) | 83.02 (-1.98) | 18.18 |
| SVM | PNR | 86.74 | 77.65 (-9.09) | 86.10 (-0.64) | 86.28 (-0.46) | 29.42 |
| Logistic regression | PDR | 81.97 | 81.57 (-0.40) | 81.36 (-0.61) | 81.15 (-0.82) | 6.06 |
| Logistic regression | PNR | 80.49 | 79.92 (-0.57) | 80.62 (+0.13) | 80.16 (-0.33) | 3.42 |
| XGBoost | PDR | 87.22 | 87.14 (-0.08) | 86.62 (-0.60) | 86.81 (-0.41) | 4.17 |
| XGBoost | PNR | 89.20 | 89.22 (+0.02) | 89.39 (+0.19) | 89.00 (-0.20) | 3.92 |

## 2. Accuracy per sport pair (%)

| Model | Protocol | Scenario | track & field vs football | track & field vs baseball | track & field vs swimming | track & field vs badminton | football vs baseball | football vs swimming | football vs badminton | baseball vs swimming | baseball vs badminton | swimming vs badminton |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SVM | PDR | A | 72.87 | 84.25 | 88.12 | 92.39 | 74.71 | 87.60 | 82.50 | 90.80 | 85.90 | 90.91 |
| SVM | PDR | B | 68.62 | 77.40 | 75.25 | 84.78 | 71.26 | 88.37 | 75.00 | 83.91 | 84.62 | 72.73 |
| SVM | PDR | C | 77.66 | 84.25 | 88.12 | 93.48 | 78.74 | 89.92 | 86.67 | 90.80 | 87.18 | 93.94 |
| SVM | PDR | D | 70.74 | 82.19 | 84.16 | 91.30 | 73.56 | 86.82 | 78.33 | 88.51 | 89.74 | 84.85 |
| SVM | PNR | A | 78.19 | 93.15 | 80.39 | 92.47 | 80.92 | 88.37 | 80.00 | 94.25 | 88.46 | 91.18 |
| SVM | PNR | B | 70.21 | 87.67 | 70.59 | 79.57 | 75.72 | 85.27 | 69.17 | 91.95 | 84.62 | 61.76 |
| SVM | PNR | C | 77.66 | 92.47 | 83.33 | 91.40 | 79.19 | 86.82 | 79.17 | 94.25 | 88.46 | 88.24 |
| SVM | PNR | D | 76.06 | 93.15 | 81.37 | 92.47 | 80.35 | 89.15 | 77.50 | 93.10 | 88.46 | 91.18 |
| Logistic regression | PDR | A | 69.15 | 78.08 | 84.16 | 81.52 | 71.84 | 89.92 | 79.17 | 83.91 | 91.03 | 90.91 |
| Logistic regression | PDR | B | 69.15 | 78.08 | 83.17 | 80.43 | 72.99 | 88.37 | 80.83 | 85.06 | 89.74 | 87.88 |
| Logistic regression | PDR | C | 68.09 | 78.08 | 84.16 | 80.43 | 72.99 | 87.60 | 80.00 | 81.61 | 89.74 | 90.91 |
| Logistic regression | PDR | D | 69.15 | 78.08 | 82.18 | 79.35 | 74.14 | 89.15 | 80.83 | 82.76 | 91.03 | 84.85 |
| Logistic regression | PNR | A | 72.34 | 84.25 | 75.49 | 77.42 | 78.03 | 82.95 | 75.00 | 87.36 | 89.74 | 82.35 |
| Logistic regression | PNR | B | 71.28 | 83.56 | 75.49 | 76.34 | 78.61 | 81.40 | 74.17 | 86.21 | 89.74 | 82.35 |
| Logistic regression | PNR | C | 71.81 | 87.67 | 73.53 | 77.42 | 78.61 | 82.17 | 72.50 | 86.21 | 91.03 | 85.29 |
| Logistic regression | PNR | D | 72.87 | 84.25 | 73.53 | 76.34 | 78.03 | 82.95 | 74.17 | 87.36 | 89.74 | 82.35 |
| XGBoost | PDR | A | 81.91 | 85.62 | 84.16 | 94.57 | 79.89 | 91.47 | 91.67 | 89.66 | 88.46 | 84.85 |
| XGBoost | PDR | B | 78.72 | 84.93 | 86.14 | 94.57 | 81.61 | 89.92 | 90.00 | 89.66 | 91.03 | 84.85 |
| XGBoost | PDR | C | 80.85 | 84.25 | 85.15 | 93.48 | 81.03 | 92.25 | 87.50 | 89.66 | 87.18 | 84.85 |
| XGBoost | PDR | D | 80.32 | 83.56 | 84.16 | 95.65 | 80.46 | 92.25 | 87.50 | 89.66 | 89.74 | 84.85 |
| XGBoost | PNR | A | 83.51 | 89.73 | 87.25 | 95.70 | 84.97 | 93.02 | 87.50 | 91.95 | 87.18 | 91.18 |
| XGBoost | PNR | B | 86.17 | 90.41 | 86.27 | 93.55 | 85.55 | 90.70 | 86.67 | 91.95 | 89.74 | 91.18 |
| XGBoost | PNR | C | 84.57 | 93.15 | 83.33 | 93.55 | 85.55 | 93.02 | 89.17 | 91.95 | 88.46 | 91.18 |
| XGBoost | PNR | D | 80.32 | 90.41 | 87.25 | 95.70 | 84.97 | 92.25 | 87.50 | 91.95 | 88.46 | 91.18 |

## 3. What this shows

- **SVM is clearly affected.** Without scaling, mean accuracy drops by about 7–9 points, and single pairs change by up to about 18–29 points. Switching the scaling method changes PDR by about 2 points, and fitting the scaler on all rows (leakage) changes PDR by about 2 points.
- **Logistic regression is only mildly affected** (all changes under 1 point on average, up to about 3–6 points for single pairs), because it is a linear model whose decision mainly depends on scale through regularisation.
- **XGBoost is almost unaffected** (changes under 1 point), as expected for tree models.
- Conclusion: whether and how features are scaled, and which rows the scaling parameters are computed from, can change results substantially for scale-sensitive models such as SVM, which the original paper also used. The scaling procedure therefore has to be disclosed.
- Seed 42 only; differences of about 1 point are within the seed-to-seed variation reported for item 6.
