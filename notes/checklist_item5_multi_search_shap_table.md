# Checklist Item 5 (Hyperparameters) — SHAP Table with 10 Independent Re-tunings

The paper tuned XGBoost by cross-validated random search but did not report the final hyperparameters, so a reproducer has to search again. Here 10 independent random searches (search seeds 1–10, 20 draws each, 5-fold stratified CV) stand for 10 different researchers. Split, scaling and SMOTE stay at the 80/20 baseline with seed 42, so only the hyperparameters change. All 10 searches are reported.

Search space: n_estimators 50–500, max_depth 2–10, learning_rate 0.01–0.3, subsample and colsample_bytree 0.6–1.0.

✓ = same as the paper's Table 3, ✗ = different.

## Paper-description reconstruction (PDR)

| Sports types | SHAP Value (147 trees, depth 8) | SHAP Value (re-tuned by 10 searches: most frequent top element, and how many of 10 differ from the 147/8 result) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (10/10) — **0/10 differ** |
| track & field vs baseball | BMI ✓ (17.7%) | BMI ✓ (10/10) — **0/10 differ** |
| track & field vs swimming | sit and reach ✓ (17.3%) | sit and reach ✓ (9/10); also sargent jump 1 — **1/10 differ** |
| track & field vs badminton | standing long jump ✓ (16.7%) | standing long jump ✓ (10/10) — **0/10 differ** |
| football vs baseball | BMI ✓ (18.3%) | BMI ✓ (10/10) — **0/10 differ** |
| football vs swimming | sit up ✓ (16.8%) | sit up ✓ (10/10) — **0/10 differ** |
| football vs badminton | sit up ✓ (23.8%) | sit up ✓ (10/10) — **0/10 differ** |
| baseball vs swimming | sit up ✓ (24.7%) | sit up ✓ (10/10) — **0/10 differ** |
| baseball vs badminton | sit up ✓ (23.2%) | sit up ✓ (10/10) — **0/10 differ** |
| swimming vs badminton | side step ✗ (24.2%) | side step ✗ (10/10) — **0/10 differ** |
| **Matches with paper** | **9/10** | **8–9/10 across the 10 searches** |

Matches with paper for each search (seed 1–10): 9, 9, 9, 9, 9, 9, 9, 9, 9, 8.

## Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (147 trees, depth 8) | SHAP Value (re-tuned by 10 searches: most frequent top element, and how many of 10 differ from the 147/8 result) |
|---|---|---|
| track & field vs football | standing long jump ✓ (17.3%) | standing long jump ✓ (10/10) — **0/10 differ** |
| track & field vs baseball | BMI ✓ (16.6%) | BMI ✓ (10/10) — **0/10 differ** |
| track & field vs swimming | sit and reach ✓ (18.2%) | sit and reach ✓ (10/10) — **0/10 differ** |
| track & field vs badminton | standing long jump ✓ (17.7%) | standing long jump ✓ (10/10) — **0/10 differ** |
| football vs baseball | BMI ✓ (16.0%) | BMI ✓ (10/10) — **0/10 differ** |
| football vs swimming | sit up ✓ (19.3%) | sit up ✓ (10/10) — **0/10 differ** |
| football vs badminton | sit up ✓ (25.3%) | sit up ✓ (10/10) — **0/10 differ** |
| baseball vs swimming | sit up ✓ (22.7%) | sit up ✓ (10/10) — **0/10 differ** |
| baseball vs badminton | sit up ✓ (24.5%) | sit up ✓ (10/10) — **0/10 differ** |
| swimming vs badminton | side step ✗ (19.7%) | side step ✗ (7/10); also standing long jump 3 — **3/10 differ** |
| **Matches with paper** | **9/10** | **9/10 in every search** |

Matches with paper for each search (seed 1–10): 9, 9, 9, 9, 9, 9, 9, 9, 9, 9.

In short: re-tuning changed the most important element in 1 of 100 pair-searches for PDR and 3 of 100 for PNR, so the SHAP ranking is robust to the choice of hyperparameters in this dataset.
