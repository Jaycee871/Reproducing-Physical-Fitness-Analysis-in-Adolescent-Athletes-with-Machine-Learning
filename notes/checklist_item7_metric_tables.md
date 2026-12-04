# Checklist Item 7. Metrics & Test Size

Item 7 is about how results are evaluated rather than which physical fitness element is most important, so it uses the same three-column layout with evaluation results instead of SHAP values. All numbers come from the 80/20 baseline (`reproduction/results/xgboost_10pair_results.csv`). F1-score uses the second sport of each pair as the positive class.

## A. Accuracy vs F1-score

If only accuracy is reported, imbalanced pairs look good even when the smaller class is often missed. Pairs with a gap of 25 points or more between accuracy (%) and F1 × 100 are marked ⚠.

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

## B. Test-set size

With few test rows, a single wrong prediction moves accuracy by several points, so a difference between two results can be only one or two predictions.

### Paper-description reconstruction (PDR)

| Sports types | Test rows | One wrong prediction changes accuracy by (points) |
|---|---|---|
| track & field vs football | 188 | 0.53 |
| track & field vs baseball | 146 | 0.68 |
| track & field vs swimming | 101 | 0.99 |
| track & field vs badminton | 92 | 1.09 |
| football vs baseball | 174 | 0.57 |
| football vs swimming | 129 | 0.78 |
| football vs badminton | 120 | 0.83 |
| baseball vs swimming | 87 | 1.15 |
| baseball vs badminton | 78 | 1.28 |
| swimming vs badminton | 33 | 3.03 |

### Public-notebook reconstruction (PNR)

| Sports types | Test rows | One wrong prediction changes accuracy by (points) |
|---|---|---|
| track & field vs football | 188 | 0.53 |
| track & field vs baseball | 146 | 0.68 |
| track & field vs swimming | 102 | 0.98 |
| track & field vs badminton | 93 | 1.08 |
| football vs baseball | 173 | 0.58 |
| football vs swimming | 129 | 0.78 |
| football vs badminton | 120 | 0.83 |
| baseball vs swimming | 87 | 1.15 |
| baseball vs badminton | 78 | 1.28 |
| swimming vs badminton | 34 | 2.94 |

## What this shows

- Football vs badminton reaches about 88–92% accuracy, but F1 is only 0.44–0.50: the model finds about half of the badminton players. Reporting accuracy alone would hide this, so the metrics (and the positive class for F1) must be stated.
- Swimming vs badminton has only 33–34 test rows, so one wrong prediction changes accuracy by about 3 points; the test-set size must be reported so readers can judge whether a difference is meaningful.
