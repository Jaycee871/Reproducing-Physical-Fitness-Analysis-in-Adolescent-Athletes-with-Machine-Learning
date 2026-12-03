# 10-Pair Binary XGBoost Reproduction — 20/80 Train/Test Split

This report reconstructs the paper's ten pairwise binary XGBoost tasks using the preserved public dataset.

Two reconstruction protocols are run side by side because the paper text and public notebook describe different scaling procedures.

**Sensitivity variant:** this report repeats the main reproduction with the train/test ratio reversed — 20% training and 80% testing — while every other setting is unchanged. The paper itself uses 80/20, so the paper-reported values are shown only as a reference point, not as a like-for-like target.

## 1. Published protocol being reproduced

- Five sports produce 10 unique two-sport combinations.
- The paper describes an 80/20 train/test split with class ratios maintained. **This variant uses 20/80 instead.**
- The paper describes feature scaling to the range -1 to 1.
- The paper describes SMOTE balancing of the minority class to the majority class at 1:1.
- The paper reports XGBoost pairwise Accuracy, AUROC, and F1-score.

## 2. Important scope boundary

The paper states that hyperparameters were optimized by random search over 1,000 epochs. The public notebook does not provide a complete recoverable set of optimized XGBoost parameters for all ten pairs.

For this time-bounded reproduction, all ten pairs use the final XGBoost configuration visibly present in the public notebook:

- n_estimators = 147
- max_depth = 8
- max_features = 0.353969
- random_state = 42

The notebook max_features argument is preserved as written and is not silently reinterpreted as colsample_bytree.
Therefore this is a fixed-public-configuration pairwise reproduction, not a full reproduction of the unpublished 1,000-epoch search history.

## 3. Split-count audit

| Sport | Public dataset total | Reconstructed train | Reconstructed test | Paper-reported train | Paper-reported test | Match? |
|---|---:|---:|---:|---:|---:|---|
| track & field | 402 | 80 | 322 | 322 | 80 | No |
| football | 537 | 107 | 430 | 429 | 108 | No |
| baseball | 328 | 66 | 262 | 262 | 60 | No |
| swimming | 105 | 21 | 84 | 84 | 21 | No |
| badminton | 62 | 12 | 50 | 50 | 12 | No |

The paper-reported counts are for its 80/20 split, so they are not expected to match this 20/80 variant; they are kept for reference.

## 4. Reconstruction protocols

### A. Paper-description reconstruction

public CSV -> one five-class stratified 20/80 split -> select each sport pair -> MinMaxScaler(-1, 1) fit on pair training data -> SMOTE on pair training data -> fixed XGBoost configuration

### B. Public-notebook reconstruction

public CSV -> select each sport pair -> pair-specific stratified 20/80 split -> StandardScaler fit on pair training data -> SMOTE on pair training data -> fixed XGBoost configuration

For both protocols, the second sport named in each pair is encoded as class 1 only so that AUROC/F1 can be computed consistently. This is a reconstruction convention, not a claim about the original class-ID mapping.

## 5. Ten-pair accuracy comparison

| Pair | Paper reported | Paper-description | Gap (pp) | Public-notebook | Gap (pp) |
|---|---:|---:|---:|---:|---:|
| track & field vs football | 86.70% | 75.53% | -11.17 | 75.93% | -10.77 |
| track & field vs baseball | 89.04% | 80.48% | -8.56 | 83.05% | -5.99 |
| track & field vs swimming | 92.16% | 80.05% | -12.11 | 79.06% | -13.10 |
| track & field vs badminton | 93.55% | 85.75% | -7.80 | 85.75% | -7.80 |
| football vs baseball | 87.28% | 77.89% | -9.39 | 77.31% | -9.97 |
| football vs swimming | 91.47% | 90.86% | -0.61 | 88.52% | -2.95 |
| football vs badminton | 90.00% | 84.17% | -5.83 | 84.58% | -5.42 |
| baseball vs swimming | 91.95% | 85.84% | -6.11 | 86.46% | -5.49 |
| baseball vs badminton | 91.03% | 89.42% | -1.61 | 90.06% | -0.97 |
| swimming vs badminton | 88.28% | 79.85% | -8.43 | 81.34% | -6.94 |

- Published mean accuracy across 10 pairs: **90.15%**
- Paper-description reconstruction mean accuracy: **82.98%**
- Public-notebook reconstruction mean accuracy: **83.21%**
- Mean absolute accuracy gap, paper-description protocol: **7.16 percentage points**
- Mean absolute accuracy gap, public-notebook protocol: **6.94 percentage points**

## 6. Reconstructed AUROC and F1

The values below use the second sport in each pair as the positive class. Because the original numeric class encoding is not public, these values should not be treated as a label-identical replication of the published AUROC/F1.

| Pair | Paper AUROC | Paper-desc AUROC | Notebook AUROC | Paper F1 | Paper-desc F1 | Notebook F1 |
|---|---:|---:|---:|---:|---:|---:|
| track & field vs football | 0.84 | 0.839 | 0.852 | 0.86 | 0.798 | 0.794 |
| track & field vs baseball | 0.93 | 0.893 | 0.898 | 0.89 | 0.790 | 0.811 |
| track & field vs swimming | 0.89 | 0.816 | 0.855 | 0.87 | 0.526 | 0.555 |
| track & field vs badminton | 0.79 | 0.801 | 0.837 | 0.86 | 0.454 | 0.555 |
| football vs baseball | 0.88 | 0.837 | 0.828 | 0.87 | 0.685 | 0.697 |
| football vs swimming | 0.92 | 0.939 | 0.881 | 0.86 | 0.689 | 0.624 |
| football vs badminton | 0.73 | 0.737 | 0.799 | 0.76 | 0.356 | 0.339 |
| baseball vs swimming | 0.94 | 0.916 | 0.934 | 0.98 | 0.720 | 0.722 |
| baseball vs badminton | 0.91 | 0.947 | 0.950 | 0.82 | 0.727 | 0.735 |
| swimming vs badminton | 0.74 | 0.878 | 0.904 | 0.80 | 0.738 | 0.779 |

## 7. Confusion matrices

### track & field vs football — Paper-description

| Actual / Predicted | track & field | football |
|---|---:|---:|
| track & field | 204 | 118 |
| football | 66 | 364 |

### track & field vs football — Public-notebook

| Actual / Predicted | track & field | football |
|---|---:|---:|
| track & field | 222 | 100 |
| football | 81 | 349 |

### track & field vs baseball — Paper-description

| Actual / Predicted | track & field | baseball |
|---|---:|---:|
| track & field | 255 | 67 |
| baseball | 47 | 215 |

### track & field vs baseball — Public-notebook

| Actual / Predicted | track & field | baseball |
|---|---:|---:|
| track & field | 272 | 50 |
| baseball | 49 | 213 |

### track & field vs swimming — Paper-description

| Actual / Predicted | track & field | swimming |
|---|---:|---:|
| track & field | 280 | 42 |
| swimming | 39 | 45 |

### track & field vs swimming — Public-notebook

| Actual / Predicted | track & field | swimming |
|---|---:|---:|
| track & field | 268 | 54 |
| swimming | 31 | 53 |

### track & field vs badminton — Paper-description

| Actual / Predicted | track & field | badminton |
|---|---:|---:|
| track & field | 297 | 25 |
| badminton | 28 | 22 |

### track & field vs badminton — Public-notebook

| Actual / Predicted | track & field | badminton |
|---|---:|---:|
| track & field | 286 | 36 |
| badminton | 17 | 33 |

### football vs baseball — Paper-description

| Actual / Predicted | football | baseball |
|---|---:|---:|
| football | 373 | 57 |
| baseball | 96 | 166 |

### football vs baseball — Public-notebook

| Actual / Predicted | football | baseball |
|---|---:|---:|
| football | 354 | 76 |
| baseball | 81 | 181 |

### football vs swimming — Paper-description

| Actual / Predicted | football | swimming |
|---|---:|---:|
| football | 415 | 15 |
| swimming | 32 | 52 |

### football vs swimming — Public-notebook

| Actual / Predicted | football | swimming |
|---|---:|---:|
| football | 406 | 24 |
| swimming | 35 | 49 |

### football vs badminton — Paper-description

| Actual / Predicted | football | badminton |
|---|---:|---:|
| football | 383 | 47 |
| badminton | 29 | 21 |

### football vs badminton — Public-notebook

| Actual / Predicted | football | badminton |
|---|---:|---:|
| football | 387 | 43 |
| badminton | 31 | 19 |

### baseball vs swimming — Paper-description

| Actual / Predicted | baseball | swimming |
|---|---:|---:|
| baseball | 234 | 28 |
| swimming | 21 | 63 |

### baseball vs swimming — Public-notebook

| Actual / Predicted | baseball | swimming |
|---|---:|---:|
| baseball | 239 | 24 |
| swimming | 23 | 61 |

### baseball vs badminton — Paper-description

| Actual / Predicted | baseball | badminton |
|---|---:|---:|
| baseball | 235 | 27 |
| badminton | 6 | 44 |

### baseball vs badminton — Public-notebook

| Actual / Predicted | baseball | badminton |
|---|---:|---:|
| baseball | 238 | 24 |
| badminton | 7 | 43 |

### swimming vs badminton — Paper-description

| Actual / Predicted | swimming | badminton |
|---|---:|---:|
| swimming | 69 | 15 |
| badminton | 12 | 38 |

### swimming vs badminton — Public-notebook

| Actual / Predicted | swimming | badminton |
|---|---:|---:|
| swimming | 65 | 19 |
| badminton | 6 | 44 |

## 8. Reproducibility findings to retain

- The paper reports 1,434 subjects in Methods, while its abstract reports 1,489.
- The public CSV contains 1,434 rows.
- The paper's stated per-class split counts do not fully match the public CSV reconstruction; baseball is the visible discrepancy.
- The public notebook uses StandardScaler, whereas the paper describes scaling to -1 to 1.
- The public notebook does not define the original pairwise X/y construction or numeric target encoding.
- The public notebook's stored five-class counts total 2,427, which does not match the public CSV.
- The paper's complete 1,000-epoch pair-specific hyperparameter search cannot be exactly reconstructed from the public notebook alone.

## 9. Environment

- pandas: 3.0.5
- scikit-learn: 1.9.1
- imbalanced-learn: 0.14.2
- xgboost: 3.2.0
