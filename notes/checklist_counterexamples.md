# Reproducibility Checklist — Counterexample Experiments

Each experiment changes **one** checklist item on purpose (or does it the wrong way) and keeps everything else at the baseline: 80/20 split, fixed public-notebook XGBoost configuration (147 trees, depth 8), scaling and SMOTE fit on training data only, random_state 42. If the result changes, a reader who does not know that detail cannot reproduce the reported numbers — which is why the item must be disclosed.

- **PDR** = paper-description reconstruction (five-sport split first, scaling to [-1, 1]).
- **PNR** = public-notebook reconstruction (pair selected first, standardisation).
- **SHAP matches** = number of the 10 sport pairs whose top SHAP feature equals the paper's Table 3.
- Main run environment: Python 3.13.18, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.2.0.

## 1. Summary

| Item | Counterexample | Protocol | Mean accuracy (%) | Δ vs baseline | Largest single-pair Δ | Mean AUROC | SHAP matches | Track & field vs football (top SHAP) |
|---|---|---|---|---|---|---|---|---|
| — | **Baseline** | PDR | 87.22 | — | — | 0.906 | 9/10 | standing long jump (17.3%) |
| — | **Baseline** | PNR | 89.20 | — | — | 0.920 | 9/10 | standing long jump (17.3%) |
| 1 Data source & sample size | Remove 6 baseball rows (1,428 rows, matching the paper's split counts) | PDR | 86.40 | -0.82 | 9.09 | 0.897 | 9/10 | standing long jump (18.2%) |
| 1 Data source & sample size | Remove 6 baseball rows (1,428 rows, matching the paper's split counts) | PNR | 89.32 | +0.12 | 7.63 | 0.918 | 9/10 | standing long jump (17.3%) |
| 1 Data source & sample size | Remove 10% of every sport (1,290 rows) | PDR | 87.45 | +0.23 | 10.35 | 0.922 | 8/10 | standing long jump (15.8%) |
| 1 Data source & sample size | Remove 10% of every sport (1,290 rows) | PNR | 88.54 | -0.66 | 11.18 | 0.927 | 9/10 | standing long jump (16.3%) |
| 2 Data split | Train/test 20/80 instead of 80/20 | PDR | 82.98 | -4.24 | 8.82 | 0.860 | 6/10 | weight(kg) (18.2%) |
| 2 Data split | Train/test 20/80 instead of 80/20 | PNR | 83.21 | -5.99 | 9.95 | 0.874 | 7/10 | standing long jump (15.2%) |
| 3 Scaling | Fit scaler on all rows incl. test set (leakage) | PDR | 86.81 | -0.41 | 4.17 | 0.905 | 9/10 | standing long jump (17.3%) |
| 3 Scaling | Fit scaler on all rows incl. test set (leakage) | PNR | 89.00 | -0.20 | 3.19 | 0.912 | 9/10 | standing long jump (17.4%) |
| 4 Class imbalance | No SMOTE | PDR | 87.50 | +0.28 | 6.06 | 0.904 | 9/10 | standing long jump (19.4%) |
| 4 Class imbalance | No SMOTE | PNR | 90.49 | +1.29 | 6.45 | 0.916 | 9/10 | standing long jump (17.7%) |
| 4 Class imbalance | SMOTE before splitting (leakage) | PDR | 94.54 | +7.32 | 13.30 | 0.982 | 8/10 | standing long jump (18.2%) |
| 4 Class imbalance | SMOTE before splitting (leakage) | PNR | 93.43 | +4.23 | 9.24 | 0.979 | 7/10 | standing long jump (16.4%) |
| 5 Model & hyperparameters | XGBoost default hyperparameters | PDR | 87.42 | +0.20 | 2.87 | 0.914 | 9/10 | standing long jump (16.8%) |
| 5 Model & hyperparameters | XGBoost default hyperparameters | PNR | 89.36 | +0.16 | 3.23 | 0.920 | 9/10 | standing long jump (17.0%) |
| 5 Model & hyperparameters | Re-tuned by 5-fold CV random search (20 draws) | PDR | 87.86 | +0.64 | 6.06 | 0.915 | 9/10 | standing long jump (15.8%) |
| 5 Model & hyperparameters | Re-tuned by 5-fold CV random search (20 draws) | PNR | 90.27 | +1.07 | 5.13 | 0.926 | 9/10 | standing long jump (17.5%) |
| 3 Scaling | No scaling | PDR | 87.14 | -0.08 | 3.19 | 0.905 | 9/10 | standing long jump (17.2%) |
| 3 Scaling | No scaling | PNR | 89.22 | +0.02 | 2.66 | 0.911 | 9/10 | standing long jump (18.3%) |
| 6 Randomness | Random seed 1 instead of 42 | PDR | 88.32 | +1.10 | 7.92 | 0.913 | 8/10 | standing long jump (16.5%) |
| 6 Randomness | Random seed 1 instead of 42 | PNR | 87.68 | -1.52 | 8.83 | 0.906 | 8/10 | standing long jump (17.6%) |
| 8 Execution environment | Older packages: Python 3.8.20, scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6 | PDR | 87.31 | +0.09 | 2.50 | 0.905 | 9/10 | standing long jump (18.2%) |
| 8 Execution environment | Older packages: Python 3.8.20, scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6 | PNR | 89.01 | -0.19 | 2.94 | 0.919 | 9/10 | standing long jump (18.0%) |

## 2. Accuracy per sport pair (%)

| Scenario | Protocol | track & field vs football | track & field vs baseball | track & field vs swimming | track & field vs badminton | football vs baseball | football vs swimming | football vs badminton | baseball vs swimming | baseball vs badminton | swimming vs badminton |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | PDR | 81.91 | 85.62 | 84.16 | 94.57 | 79.89 | 91.47 | 91.67 | 89.66 | 88.46 | 84.85 |
| Baseline | PNR | 83.51 | 89.73 | 87.25 | 95.70 | 84.97 | 93.02 | 87.50 | 91.95 | 87.18 | 91.18 |
| 1: Remove 6 baseball rows (1,428 rows, matching the paper's split counts) | PDR | 79.37 | 82.07 | 85.29 | 93.55 | 81.98 | 91.47 | 89.17 | 90.59 | 94.74 | 75.76 |
| 1: Remove 6 baseball rows (1,428 rows, matching the paper's split counts) | PNR | 83.51 | 87.59 | 87.25 | 95.70 | 81.98 | 93.02 | 87.50 | 90.70 | 94.81 | 91.18 |
| 1: Remove 10% of every sport (1,290 rows) | PDR | 82.84 | 83.97 | 94.51 | 91.57 | 80.13 | 89.66 | 88.89 | 91.03 | 88.57 | 83.33 |
| 1: Remove 10% of every sport (1,290 rows) | PNR | 85.80 | 81.82 | 94.57 | 95.24 | 83.33 | 92.24 | 95.37 | 89.74 | 87.32 | 80.00 |
| 2: Train/test 20/80 instead of 80/20 | PDR | 75.53 | 80.48 | 80.05 | 85.75 | 77.89 | 90.86 | 84.17 | 85.84 | 89.42 | 79.85 |
| 2: Train/test 20/80 instead of 80/20 | PNR | 75.93 | 83.05 | 79.06 | 85.75 | 77.31 | 88.52 | 84.58 | 86.46 | 90.06 | 81.34 |
| 3: Fit scaler on all rows incl. test set (leakage) | PDR | 80.32 | 83.56 | 84.16 | 95.65 | 80.46 | 92.25 | 87.50 | 89.66 | 89.74 | 84.85 |
| 3: Fit scaler on all rows incl. test set (leakage) | PNR | 80.32 | 90.41 | 87.25 | 95.70 | 84.97 | 92.25 | 87.50 | 91.95 | 88.46 | 91.18 |
| 4: No SMOTE | PDR | 80.85 | 84.25 | 84.16 | 91.30 | 81.61 | 92.25 | 89.17 | 90.80 | 89.74 | 90.91 |
| 4: No SMOTE | PNR | 86.70 | 93.15 | 91.18 | 89.25 | 84.97 | 93.02 | 89.17 | 96.55 | 89.74 | 91.18 |
| 4: SMOTE before splitting (leakage) | PDR | 84.58 | 91.59 | 97.21 | 97.67 | 87.38 | 97.67 | 97.67 | 97.21 | 96.28 | 98.15 |
| 4: SMOTE before splitting (leakage) | PNR | 88.37 | 91.30 | 95.03 | 95.03 | 88.84 | 96.74 | 96.74 | 94.70 | 94.70 | 92.86 |
| 5: XGBoost default hyperparameters | PDR | 80.85 | 85.62 | 84.16 | 93.48 | 82.76 | 92.25 | 90.83 | 89.66 | 89.74 | 84.85 |
| 5: XGBoost default hyperparameters | PNR | 84.57 | 90.41 | 87.25 | 92.47 | 87.28 | 93.80 | 89.17 | 91.95 | 88.46 | 88.24 |
| 5: Re-tuned by 5-fold CV random search (20 draws) | PDR | 79.26 | 84.25 | 86.14 | 94.57 | 79.89 | 92.25 | 91.67 | 87.36 | 92.31 | 90.91 |
| 5: Re-tuned by 5-fold CV random search (20 draws) | PNR | 85.64 | 91.78 | 89.22 | 94.62 | 84.97 | 93.02 | 89.17 | 90.80 | 92.31 | 91.18 |
| 3: No scaling | PDR | 78.72 | 84.93 | 86.14 | 94.57 | 81.61 | 89.92 | 90.00 | 89.66 | 91.03 | 84.85 |
| 3: No scaling | PNR | 86.17 | 90.41 | 86.27 | 93.55 | 85.55 | 90.70 | 86.67 | 91.95 | 89.74 | 91.18 |
| 6: Random seed 1 instead of 42 | PDR | 82.45 | 91.10 | 92.08 | 91.30 | 86.78 | 93.02 | 85.83 | 90.80 | 91.03 | 78.79 |
| 6: Random seed 1 instead of 42 | PNR | 87.23 | 87.67 | 92.16 | 90.32 | 81.50 | 89.15 | 88.33 | 89.66 | 88.46 | 82.35 |
| 8: Older packages: Python 3.8.20, scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6 | PDR | 80.85 | 84.25 | 84.16 | 95.65 | 82.18 | 91.47 | 89.17 | 90.80 | 89.74 | 84.85 |
| 8: Older packages: Python 3.8.20, scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6 | PNR | 82.45 | 89.73 | 87.25 | 93.55 | 85.55 | 93.80 | 89.17 | 91.95 | 88.46 | 88.24 |

## 3. What each counterexample shows

- **Item 1 – Data source & sample size.** Dropping 6 baseball rows (the gap between the public file and the paper's split counts) or 10% of every sport moves single-pair accuracy by up to about 10 points. Part of this is because a different row set changes which athletes fall into the test set, so the exact data version and per-class counts must be stated for anyone to obtain the same split.
- **Item 2 – Data split.** Reversing the ratio to 20/80 lowers mean accuracy by about 4–6 points and reduces SHAP agreement with the paper (see `notes/table3_essential_pf_20train_80test.md`). Split order is covered in the main reproduction (2.17-point difference).
- **Item 3 – Scaling.** Fitting the scaler on all rows (leakage) changes the numbers only slightly here, because tree models are almost scale-invariant; the effect enters through SMOTE's distance calculation. The item still matters for distance-based models and for exact replication.
- **Item 4 – Class imbalance.** Applying SMOTE before splitting lets synthetic rows reach the test set and inflates mean accuracy by several points — the largest effect of all counterexamples. Skipping SMOTE also changes the results.
- **Item 5 – Hyperparameters.** Using default parameters or re-tuning by random search leaves the mean nearly unchanged but moves single pairs by 3–6 points, so the final hyperparameters must be reported to obtain the same per-pair results.
- **Item 6 – Randomness.** Covered in the main reproduction: one run (seed 42) shows a 1.98-point PDR–PNR gap, which shrinks to 0.28 over seeds 1–30.
- **Item 7 – Metrics & test size.** Covered in the main reproduction: football vs badminton reaches about 90% accuracy but F1 ≈ 0.5; with 33–34 test rows one error moves accuracy by about 3 points.
- **Item 8 – Execution environment.** Re-running the identical baseline code under older packages (close to the paper's Python 3.7 / scikit-learn 1.2) gives different numbers from the same code and seed (single pairs differ by up to about 3 points), so package versions must be recorded.

## 4. Notes

- All counterexamples use seed 42 only; differences of about 1 point are within the seed-to-seed variation reported for item 6 (SD 0.87–1.38).
- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.
- Random search space: n_estimators 50–500, max_depth 2–10, learning_rate 0.01–0.3, subsample and colsample_bytree 0.6–1.0; 20 draws, 5-fold stratified CV.
