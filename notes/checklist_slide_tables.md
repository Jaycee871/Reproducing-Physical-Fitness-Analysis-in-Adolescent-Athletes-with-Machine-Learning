# Reproducibility Checklist — Counterexample Tables (slide version)

Both columns are our own reruns, not numbers copied from the paper. Left column: the original setting (as in the paper/public code). Right column: the counterexample setting (one change, everything else the same). Each cell is the most important element (top SHAP value) of that sport pair.
A **bold** cell on the right means the most important element (top SHAP value) of that sport pair changed.

## Item 1. Data source & sample size

Change: Every sport 50% fewer (716 rows).

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (original data, 1,434 rows) | Top SHAP feature (data: every sport 50% fewer, 716 rows) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (19.4%) |
| track & field vs baseball | BMI (17.7%) | BMI (21.2%) |
| track & field vs swimming | sit and reach (17.3%) | sit and reach (17.6%) |
| track & field vs badminton | standing long jump (16.7%) | standing long jump (18.2%) |
| football vs baseball | BMI (18.3%) | BMI (17.4%) |
| football vs swimming | sit up (16.8%) | sit up (25.9%) |
| football vs badminton | sit up (23.8%) | sit up (27.6%) |
| baseball vs swimming | sit up (24.7%) | sit up (26.6%) |
| baseball vs badminton | sit up (23.2%) | sit up (27.7%) |
| swimming vs badminton | side step (24.2%) | **sit and reach (17.9%)** |

Pairs whose most important element changed: 1 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (original data, 1,434 rows) | Top SHAP feature (data: every sport 50% fewer, 716 rows) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (17.3%) |
| track & field vs baseball | BMI (16.6%) | BMI (17.4%) |
| track & field vs swimming | sit and reach (18.2%) | **sit up (15.6%)** |
| track & field vs badminton | standing long jump (17.7%) | standing long jump (16.5%) |
| football vs baseball | BMI (16.0%) | **sit up (15.9%)** |
| football vs swimming | sit up (19.3%) | sit up (27.4%) |
| football vs badminton | sit up (25.3%) | sit up (31.7%) |
| baseball vs swimming | sit up (22.7%) | sit up (29.2%) |
| baseball vs badminton | sit up (24.5%) | sit up (26.7%) |
| swimming vs badminton | side step (19.7%) | **sit and reach (16.2%)** |

Pairs whose most important element changed: 3 of 10.

## Item 2. Data split

Change: Train/test 20/80 instead of 80/20.

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (80/20) | Top SHAP feature (20/80) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | **weight(kg) (18.2%)** |
| track & field vs baseball | BMI (17.7%) | BMI (22.2%) |
| track & field vs swimming | sit and reach (17.3%) | **push up (16.4%)** |
| track & field vs badminton | standing long jump (16.7%) | standing long jump (19.5%) |
| football vs baseball | BMI (18.3%) | BMI (13.6%) |
| football vs swimming | sit up (16.8%) | sit up (18.4%) |
| football vs badminton | sit up (23.8%) | sit up (19.2%) |
| baseball vs swimming | sit up (24.7%) | sit up (25.5%) |
| baseball vs badminton | sit up (23.2%) | **grip strength (L) (24.9%)** |
| swimming vs badminton | side step (24.2%) | side step (23.7%) |

Pairs whose most important element changed: 3 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (80/20) | Top SHAP feature (20/80) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (15.2%) |
| track & field vs baseball | BMI (16.6%) | BMI (19.1%) |
| track & field vs swimming | sit and reach (18.2%) | **sit up (19.7%)** |
| track & field vs badminton | standing long jump (17.7%) | standing long jump (16.5%) |
| football vs baseball | BMI (16.0%) | BMI (15.6%) |
| football vs swimming | sit up (19.3%) | sit up (17.4%) |
| football vs badminton | sit up (25.3%) | sit up (20.4%) |
| baseball vs swimming | sit up (22.7%) | sit up (27.1%) |
| baseball vs badminton | sit up (24.5%) | **grip strength (L) (23.5%)** |
| swimming vs badminton | side step (19.7%) | **sit and reach (23.4%)** |

Pairs whose most important element changed: 3 of 10.

## Item 3. Scaling

Change: No scaling (SVM, because XGBoost is almost unaffected by scaling).

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (with scaling) | Top SHAP feature (no scaling) |
|---|---|---|
| track & field vs football | sargent jump (22.4%) | **standing long jump (35.8%)** |
| track & field vs baseball | BMI (14.3%) | **standing long jump (24.4%)** |
| track & field vs swimming | sit and reach (16.5%) | **standing long jump (22.9%)** |
| track & field vs badminton | standing long jump (16.1%) | standing long jump (33.4%) |
| football vs baseball | BMI (20.4%) | **weight(kg) (15.2%)** |
| football vs swimming | sit up (21.0%) | sit up (21.0%) |
| football vs badminton | sit up (21.8%) | sit up (30.9%) |
| baseball vs swimming | sit up (21.8%) | sit up (21.4%) |
| baseball vs badminton | sit up (18.6%) | sit up (21.6%) |
| swimming vs badminton | side step (21.9%) | **standing long jump (29.6%)** |

Pairs whose most important element changed: 5 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (with scaling) | Top SHAP feature (no scaling) |
|---|---|---|
| track & field vs football | standing long jump (18.3%) | standing long jump (39.8%) |
| track & field vs baseball | sargent jump (15.7%) | **standing long jump (24.1%)** |
| track & field vs swimming | sit and reach (16.4%) | **standing long jump (18.1%)** |
| track & field vs badminton | standing long jump (15.6%) | standing long jump (34.3%) |
| football vs baseball | BMI (24.3%) | **weight(kg) (16.0%)** |
| football vs swimming | sit up (21.1%) | sit up (22.6%) |
| football vs badminton | sit up (25.1%) | sit up (29.9%) |
| baseball vs swimming | sit up (23.8%) | sit up (23.3%) |
| baseball vs badminton | sit up (19.6%) | sit up (21.9%) |
| swimming vs badminton | side step (20.2%) | **standing long jump (32.7%)** |

Pairs whose most important element changed: 4 of 10.

## Item 4. Class imbalance

Change: SMOTE before splitting.

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (SMOTE on training data only) | Top SHAP feature (SMOTE before splitting) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (18.2%) |
| track & field vs baseball | BMI (17.7%) | BMI (15.4%) |
| track & field vs swimming | sit and reach (17.3%) | sit and reach (21.5%) |
| track & field vs badminton | standing long jump (16.7%) | standing long jump (13.7%) |
| football vs baseball | BMI (18.3%) | BMI (18.2%) |
| football vs swimming | sit up (16.8%) | sit up (17.3%) |
| football vs badminton | sit up (23.8%) | sit up (23.0%) |
| baseball vs swimming | sit up (24.7%) | sit up (26.4%) |
| baseball vs badminton | sit up (23.2%) | **grip strength (L) (24.2%)** |
| swimming vs badminton | side step (24.2%) | side step (20.9%) |

Pairs whose most important element changed: 1 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (SMOTE on training data only) | Top SHAP feature (SMOTE before splitting) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (16.4%) |
| track & field vs baseball | BMI (16.6%) | BMI (16.3%) |
| track & field vs swimming | sit and reach (18.2%) | sit and reach (20.1%) |
| track & field vs badminton | standing long jump (17.7%) | **side step (14.7%)** |
| football vs baseball | BMI (16.0%) | BMI (19.7%) |
| football vs swimming | sit up (19.3%) | sit up (16.1%) |
| football vs badminton | sit up (25.3%) | sit up (22.6%) |
| baseball vs swimming | sit up (22.7%) | sit up (25.6%) |
| baseball vs badminton | sit up (24.5%) | **grip strength (L) (26.6%)** |
| swimming vs badminton | side step (19.7%) | side step (22.8%) |

Pairs whose most important element changed: 2 of 10.

## Item 5. Model & hyperparameters

Change: XGBoost default hyperparameters.

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (147 trees, depth 8) | Top SHAP feature (default parameters) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (16.8%) |
| track & field vs baseball | BMI (17.7%) | BMI (18.3%) |
| track & field vs swimming | sit and reach (17.3%) | sit and reach (16.3%) |
| track & field vs badminton | standing long jump (16.7%) | standing long jump (16.7%) |
| football vs baseball | BMI (18.3%) | BMI (18.2%) |
| football vs swimming | sit up (16.8%) | sit up (17.2%) |
| football vs badminton | sit up (23.8%) | sit up (24.3%) |
| baseball vs swimming | sit up (24.7%) | sit up (26.1%) |
| baseball vs badminton | sit up (23.2%) | sit up (22.4%) |
| swimming vs badminton | side step (24.2%) | side step (23.6%) |

Pairs whose most important element changed: 0 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (147 trees, depth 8) | Top SHAP feature (default parameters) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (17.0%) |
| track & field vs baseball | BMI (16.6%) | BMI (16.3%) |
| track & field vs swimming | sit and reach (18.2%) | sit and reach (18.4%) |
| track & field vs badminton | standing long jump (17.7%) | standing long jump (18.6%) |
| football vs baseball | BMI (16.0%) | BMI (16.3%) |
| football vs swimming | sit up (19.3%) | sit up (19.0%) |
| football vs badminton | sit up (25.3%) | sit up (25.1%) |
| baseball vs swimming | sit up (22.7%) | sit up (23.4%) |
| baseball vs badminton | sit up (24.5%) | sit up (24.5%) |
| swimming vs badminton | side step (19.7%) | side step (19.6%) |

Pairs whose most important element changed: 0 of 10.

## Item 6. Randomness

Change: Random seed 1 instead of 42.

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (seed 42) | Top SHAP feature (seed 1) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (16.5%) |
| track & field vs baseball | BMI (17.7%) | BMI (19.9%) |
| track & field vs swimming | sit and reach (17.3%) | sit and reach (17.2%) |
| track & field vs badminton | standing long jump (16.7%) | **sit up (13.0%)** |
| football vs baseball | BMI (18.3%) | BMI (18.1%) |
| football vs swimming | sit up (16.8%) | sit up (19.2%) |
| football vs badminton | sit up (23.8%) | sit up (21.0%) |
| baseball vs swimming | sit up (24.7%) | sit up (27.7%) |
| baseball vs badminton | sit up (23.2%) | sit up (23.6%) |
| swimming vs badminton | side step (24.2%) | side step (19.8%) |

Pairs whose most important element changed: 1 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (seed 42) | Top SHAP feature (seed 1) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (17.6%) |
| track & field vs baseball | BMI (16.6%) | BMI (18.7%) |
| track & field vs swimming | sit and reach (18.2%) | sit and reach (17.7%) |
| track & field vs badminton | standing long jump (17.7%) | **sit up (14.3%)** |
| football vs baseball | BMI (16.0%) | BMI (17.9%) |
| football vs swimming | sit up (19.3%) | sit up (19.5%) |
| football vs badminton | sit up (25.3%) | sit up (21.3%) |
| baseball vs swimming | sit up (22.7%) | sit up (22.7%) |
| baseball vs badminton | sit up (24.5%) | sit up (23.4%) |
| swimming vs badminton | side step (19.7%) | side step (19.1%) |

Pairs whose most important element changed: 1 of 10.

## Item 7. Metrics & test size

Item 7 is about evaluation, so the columns are accuracy and F1-score (80/20 baseline). ⚠ marks pairs whose accuracy looks good while F1 is low.

### Paper-description reconstruction (PDR)

| Sports types | Accuracy (%) | F1-score |
|---|---|---|
| track & field vs football | 81.91 | 0.84 |
| track & field vs baseball | 85.62 | 0.84 |
| track & field vs swimming | 84.16 | 0.64 |
| track & field vs badminton | 94.57 | 0.78 |
| football vs baseball | 79.89 | 0.74 |
| football vs swimming | 91.47 | 0.72 |
| football vs badminton | 91.67 | 0.50 ⚠ |
| baseball vs swimming | 89.66 | 0.76 |
| baseball vs badminton | 88.46 | 0.69 |
| swimming vs badminton | 84.85 | 0.81 |
| **Mean** | **87.22** | **0.73** |

### Public-notebook reconstruction (PNR)

| Sports types | Accuracy (%) | F1-score |
|---|---|---|
| track & field vs football | 83.51 | 0.86 |
| track & field vs baseball | 89.73 | 0.88 |
| track & field vs swimming | 87.25 | 0.71 |
| track & field vs badminton | 95.70 | 0.82 |
| football vs baseball | 84.97 | 0.80 |
| football vs swimming | 93.02 | 0.81 |
| football vs badminton | 87.50 | 0.44 ⚠ |
| baseball vs swimming | 91.95 | 0.83 |
| baseball vs badminton | 87.18 | 0.64 |
| swimming vs badminton | 91.18 | 0.89 |
| **Mean** | **89.20** | **0.77** |

## Item 8. Execution environment

Change: Older packages (Python 3.8, scikit-learn 1.2.2, XGBoost 1.7.6).

### Paper-description reconstruction (PDR)

| Sports types | Top SHAP feature (current packages) | Top SHAP feature (older packages) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (18.2%) |
| track & field vs baseball | BMI (17.7%) | BMI (18.6%) |
| track & field vs swimming | sit and reach (17.3%) | sit and reach (16.5%) |
| track & field vs badminton | standing long jump (16.7%) | standing long jump (16.3%) |
| football vs baseball | BMI (18.3%) | BMI (18.7%) |
| football vs swimming | sit up (16.8%) | sit up (16.7%) |
| football vs badminton | sit up (23.8%) | sit up (24.1%) |
| baseball vs swimming | sit up (24.7%) | sit up (25.9%) |
| baseball vs badminton | sit up (23.2%) | sit up (24.2%) |
| swimming vs badminton | side step (24.2%) | side step (24.3%) |

Pairs whose most important element changed: 0 of 10.

### Public-notebook reconstruction (PNR)

| Sports types | Top SHAP feature (current packages) | Top SHAP feature (older packages) |
|---|---|---|
| track & field vs football | standing long jump (17.3%) | standing long jump (18.0%) |
| track & field vs baseball | BMI (16.6%) | BMI (18.3%) |
| track & field vs swimming | sit and reach (18.2%) | sit and reach (18.7%) |
| track & field vs badminton | standing long jump (17.7%) | standing long jump (18.7%) |
| football vs baseball | BMI (16.0%) | BMI (16.2%) |
| football vs swimming | sit up (19.3%) | sit up (19.7%) |
| football vs badminton | sit up (25.3%) | sit up (25.0%) |
| baseball vs swimming | sit up (22.7%) | sit up (22.7%) |
| baseball vs badminton | sit up (24.5%) | sit up (25.1%) |
| swimming vs badminton | side step (19.7%) | side step (19.3%) |

Pairs whose most important element changed: 0 of 10.

