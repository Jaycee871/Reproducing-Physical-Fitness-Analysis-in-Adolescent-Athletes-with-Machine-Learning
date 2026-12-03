# Table 3 Reproduction — 20/80 Train/Test Split

This report rebuilds the paper's Table 3 (essential physical fitness elements per sport pair: 1st principal component, XGBoost feature importance and SHAP value) with the train/test ratio reversed to **20% training and 80% testing**. All other settings follow `run_10pair_xgboost.py`.

## 1. Lee et al. (2024) Table 3 (80/20 split, for reference)

| Sports types | 1st Principal Component (PCA) | Feature Importance | SHAP Value |
|---|---|---|---|
| track & field vs football | back muscle strength | standing long jump | standing long jump (15.9%) |
| track & field vs baseball | eye hand coordination | BMI | BMI (24.1%) |
| track & field vs swimming | body fat(%FAT) | sit and reach | sit and reach (23.9%) |
| track & field vs badminton | back muscle strength | standing long jump | standing long jump (16.6%) |
| football vs baseball | grip strength (avg) | grip strength (L) | BMI (21.6%) |
| football vs swimming | grip strength (avg) | sit up | sit up (22.0%) |
| football vs badminton | grip strength (avg) | sit up | sit up (20.7%) |
| baseball vs swimming | body fat(%FAT) | sit up | sit up (23.3%) |
| baseball vs badminton | grip strength (avg) | weight(kg) | sit up (26.6%) |
| swimming vs badminton | grip strength (avg) | grip strength (L) | grip strength (L) (20.5%) |

## 2. Paper-description reconstruction (20/80)

✓ = same as the paper, ✗ = different.

| Sports types | 1st Principal Component (PCA) | Feature Importance | SHAP Value |
|---|---|---|---|
| track & field vs football | grip strength (L) ✗ | grip strength (L) ✗ | weight(kg) ✗ (18.2%) |
| track & field vs baseball | grip strength (avg) ✗ | BMI ✓ | BMI ✓ (22.2%) |
| track & field vs swimming | grip strength (L) ✗ | push up ✗ | push up ✗ (16.4%) |
| track & field vs badminton | grip strength (L) ✗ | standing long jump ✓ | standing long jump ✓ (19.5%) |
| football vs baseball | grip strength (R) ✗ | weight(kg) ✗ | BMI ✓ (13.6%) |
| football vs swimming | back muscle strength ✗ | sit up ✓ | sit up ✓ (18.4%) |
| football vs badminton | grip strength (R) ✗ | sit up ✓ | sit up ✓ (19.2%) |
| baseball vs swimming | grip strength (R) ✗ | sit up ✓ | sit up ✓ (25.5%) |
| baseball vs badminton | grip strength (R) ✗ | grip strength (L) ✗ | grip strength (L) ✗ (24.9%) |
| swimming vs badminton | grip strength (avg) ✓ | side step ✗ | side step ✗ (23.7%) |
| **Matches with paper** | **1/10** | **5/10** | **6/10** |

## 3. Public-notebook reconstruction (20/80)

✓ = same as the paper, ✗ = different.

| Sports types | 1st Principal Component (PCA) | Feature Importance | SHAP Value |
|---|---|---|---|
| track & field vs football | grip strength (avg) ✗ | standing long jump ✓ | standing long jump ✓ (15.2%) |
| track & field vs baseball | grip strength (avg) ✗ | BMI ✓ | BMI ✓ (19.1%) |
| track & field vs swimming | back muscle strength ✗ | sit and reach ✓ | sit up ✗ (19.7%) |
| track & field vs badminton | weight(kg) ✗ | standing long jump ✓ | standing long jump ✓ (16.5%) |
| football vs baseball | grip strength (avg) ✓ | BMI ✗ | BMI ✓ (15.6%) |
| football vs swimming | grip strength (avg) ✓ | grip strength (R) ✗ | sit up ✓ (17.4%) |
| football vs badminton | grip strength (avg) ✓ | sit up ✓ | sit up ✓ (20.4%) |
| baseball vs swimming | grip strength (avg) ✗ | BMI ✗ | sit up ✓ (27.1%) |
| baseball vs badminton | grip strength (avg) ✓ | BMI ✗ | grip strength (L) ✗ (23.5%) |
| swimming vs badminton | weight(kg) ✗ | grip strength (R) ✗ | sit and reach ✗ (23.4%) |
| **Matches with paper** | **4/10** | **5/10** | **7/10** |

## 4. Track & field vs football: stability across 30 seeds

Seeds 1–30; split, SMOTE and XGBoost seeds change together.

| Protocol | Times ranked first by SHAP | Top 3 by mean SHAP share |
|---|---|---|
| Paper-description | standing long jump 22/30, sargent jump 4/30, weight(kg) 2/30 | standing long jump (16.9%), eye hand coordination (9.8%), sargent jump (8.8%) |
| Public-notebook | standing long jump 17/30, sargent jump 8/30, eye hand coordination 4/30 | standing long jump (14.8%), sargent jump (10.4%), eye hand coordination (10.0%) |

## 5. Method notes

- Data: public `sports datasets.csv` (1,434 rows); grip strength L/R/avg are kept as separate features.
- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.
- Feature importance: XGBoost `feature_importances_`.
- PCA: feature with the largest absolute loading on the 1st principal component of the scaled training data.
- The paper does not describe exactly how its PCA and SHAP percentages were computed, so PCA results and percentages may differ for methodological reasons.
- The paper used an 80/20 split; this 20/80 variant is a sensitivity check, not a like-for-like replication.
