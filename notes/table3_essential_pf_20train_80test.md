# Table 3 Reproduction — SHAP Value, 80/20 vs 20/80 Train/Test Split

This report rebuilds the SHAP value column of the paper's Table 3 (the most important physical fitness element per sport pair) and compares the original **80/20** train/test split with the reversed **20/80** split. All other settings follow `run_10pair_xgboost.py`.

## 1. Lee et al. (2024) Table 3 (80/20 split, for reference)

| Sports types | SHAP Value |
|---|---|
| track & field vs football | standing long jump (15.9%) |
| track & field vs baseball | BMI (24.1%) |
| track & field vs swimming | sit and reach (23.9%) |
| track & field vs badminton | standing long jump (16.6%) |
| football vs baseball | BMI (21.6%) |
| football vs swimming | sit up (22.0%) |
| football vs badminton | sit up (20.7%) |
| baseball vs swimming | sit up (23.3%) |
| baseball vs badminton | sit up (26.6%) |
| swimming vs badminton | grip strength (L) (20.5%) |

## 2. Paper-description reconstruction

✓ = same as the paper, ✗ = different.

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

## 3. Public-notebook reconstruction

✓ = same as the paper, ✗ = different.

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

## 4. Track & field vs football: stability across 30 seeds

Seeds 1–30; split, SMOTE and XGBoost seeds change together.

| Protocol | Times ranked first by SHAP | Top 3 by mean SHAP share |
|---|---|---|
| Paper-description | standing long jump 22/30, sargent jump 4/30, weight(kg) 2/30 | standing long jump (16.9%), eye hand coordination (9.8%), sargent jump (8.8%) |
| Public-notebook | standing long jump 17/30, sargent jump 8/30, eye hand coordination 4/30 | standing long jump (14.8%), sargent jump (10.4%), eye hand coordination (10.0%) |

## 5. Method notes

- Data: public `sports datasets.csv` (1,434 rows); grip strength L/R/avg are kept as separate features.
- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.
- The paper does not describe exactly how its SHAP percentages were computed, so percentages may differ for methodological reasons.
- The paper used an 80/20 split; this 20/80 variant is a sensitivity check, not a like-for-like replication.
