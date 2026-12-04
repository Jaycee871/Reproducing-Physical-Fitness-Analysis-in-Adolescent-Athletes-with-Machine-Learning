# Reproducibility Checklist — SHAP Tables per Item

For each checklist item, the table compares the most important physical fitness element per sport pair (top SHAP value, as in the paper's Table 3) under the baseline setting and under a counterexample setting where only that item is changed. Everything else follows the 80/20 baseline (147 trees, depth 8, scaling and SMOTE on training data only, seed 42).

✓ = same as the paper's Table 3, ✗ = different. The last row counts matches with the paper.

- Current packages: Python 3.13.18, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.2.0.
- Older packages (item 8): Python 3.8.20, scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6.
- Item 7 (metrics & test size) is about how results are evaluated rather than which feature is most important, so it has no SHAP table; its counterexamples are in the main reproduction (F1 vs accuracy, test size).

## Item 1. Data source & sample size

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (original data, 1,434 rows) | SHAP Value (data: every sport 10% fewer, 1,290 rows) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (15.8%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (20.6%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (16.8%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (15.7%) |
| football vs baseball | BMI ✓ (18.3%) | grip strength (L) ✗ (18.6%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (22.4%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (23.1%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (26.1%) |
| baseball vs badminton | sit up ✓ (23.2%) | sit up ✓ (24.3%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (20.7%) |
| **Matches with paper** | **9/10** | **8/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (original data, 1,434 rows) | SHAP Value (data: every sport 10% fewer, 1,290 rows) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (16.3%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (18.2%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (13.6%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | standing long jump ✓ (14.8%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (18.1%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (17.6%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (21.4%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (23.5%) |
| baseball vs badminton | sit up ✓ (24.5%) | sit up ✓ (25.4%) |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (19.1%) |
| **Matches with paper** | **9/10** | **9/10** |

## Item 2. Data split

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (80/20) | SHAP Value (20/80) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | weight(kg) ✗ (18.2%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (22.2%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | push up ✗ (16.4%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (19.5%) |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (13.6%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (18.4%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (19.2%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (25.5%) |
| baseball vs badminton | sit up ✓ (23.2%) | grip strength (L) ✗ (24.9%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (23.7%) |
| **Matches with paper** | **9/10** | **6/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (80/20) | SHAP Value (20/80) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (15.2%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (19.1%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit up ✗ (19.7%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | standing long jump ✓ (16.5%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (15.6%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (17.4%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (20.4%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (27.1%) |
| baseball vs badminton | sit up ✓ (24.5%) | grip strength (L) ✗ (23.5%) |
| swimming vs badminton | side step ✗ (19.7%) | sit and reach ✗ (23.4%) |
| **Matches with paper** | **9/10** | **7/10** |

## Item 3. Scaling

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (with scaling) | SHAP Value (no scaling) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (17.2%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (17.5%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (17.6%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (17.6%) |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (17.9%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (16.6%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (23.5%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (23.9%) |
| baseball vs badminton | sit up ✓ (23.2%) | sit up ✓ (23.9%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (23.8%) |
| **Matches with paper** | **9/10** | **9/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (with scaling) | SHAP Value (no scaling) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (18.3%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (16.3%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (16.9%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | standing long jump ✓ (19.1%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (16.4%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (19.6%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (25.3%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (22.9%) |
| baseball vs badminton | sit up ✓ (24.5%) | sit up ✓ (23.2%) |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (20.8%) |
| **Matches with paper** | **9/10** | **9/10** |

## Item 4. Class imbalance

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (SMOTE on training data only) | SHAP Value (SMOTE before splitting) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (18.2%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (15.4%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (21.5%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (13.7%) |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (18.2%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (17.3%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (23.0%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (26.4%) |
| baseball vs badminton | sit up ✓ (23.2%) | grip strength (L) ✗ (24.2%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (20.9%) |
| **Matches with paper** | **9/10** | **8/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (SMOTE on training data only) | SHAP Value (SMOTE before splitting) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (16.4%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (16.3%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (20.1%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | side step ✗ (14.7%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (19.7%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (16.1%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (22.6%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (25.6%) |
| baseball vs badminton | sit up ✓ (24.5%) | grip strength (L) ✗ (26.6%) |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (22.8%) |
| **Matches with paper** | **9/10** | **7/10** |

## Item 5. Model & hyperparameters

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (147 trees, depth 8) | SHAP Value (XGBoost default hyperparameters) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (16.8%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (18.3%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (16.3%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (16.7%) |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (18.2%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (17.2%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (24.3%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (26.1%) |
| baseball vs badminton | sit up ✓ (23.2%) | sit up ✓ (22.4%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (23.6%) |
| **Matches with paper** | **9/10** | **9/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (147 trees, depth 8) | SHAP Value (XGBoost default hyperparameters) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (17.0%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (16.3%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (18.4%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | standing long jump ✓ (18.6%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (16.3%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (19.0%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (25.1%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (23.4%) |
| baseball vs badminton | sit up ✓ (24.5%) | sit up ✓ (24.5%) |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (19.6%) |
| **Matches with paper** | **9/10** | **9/10** |

## Item 6. Randomness

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (seed 42) | SHAP Value (seed 1) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (16.5%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (19.9%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (17.2%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | sit up ✗ (13.0%) |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (18.1%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (19.2%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (21.0%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (27.7%) |
| baseball vs badminton | sit up ✓ (23.2%) | sit up ✓ (23.6%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (19.8%) |
| **Matches with paper** | **9/10** | **8/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (seed 42) | SHAP Value (seed 1) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (17.6%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (18.7%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (17.7%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | sit up ✗ (14.3%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (17.9%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (19.5%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (21.3%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (22.7%) |
| baseball vs badminton | sit up ✓ (24.5%) | sit up ✓ (23.4%) |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (19.1%) |
| **Matches with paper** | **9/10** | **8/10** |

## Item 8. Execution environment

### Paper-description reconstruction (PDR)

| Sports types | SHAP Value (current packages) | SHAP Value (older packages) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (18.2%) |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (18.6%) |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (16.5%) |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (16.3%) |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (18.7%) |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (16.7%) |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (24.1%) |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (25.9%) |
| baseball vs badminton | sit up ✓ (23.2%) | sit up ✓ (24.2%) |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (24.3%) |
| **Matches with paper** | **9/10** | **9/10** |

### Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (current packages) | SHAP Value (older packages) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (18.0%) |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (18.3%) |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (18.7%) |
| track & field vs badminton | standing long jump ✓ (17.7%) | standing long jump ✓ (18.7%) |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (16.2%) |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (19.7%) |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (25.0%) |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (22.7%) |
| baseball vs badminton | sit up ✓ (24.5%) | sit up ✓ (25.1%) |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (19.3%) |
| **Matches with paper** | **9/10** | **9/10** |

## Notes

- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.
- Item 3: XGBoost is a tree model and is almost unaffected by scaling. The scaling counterexample with scale-sensitive models (SVM, logistic regression) is in `notes/checklist_item3_scaling_counterexample.md` (accuracy only, because TreeSHAP does not apply to SVM).
- Only one seed per setting is shown except item 6; small differences can also come from randomness.
