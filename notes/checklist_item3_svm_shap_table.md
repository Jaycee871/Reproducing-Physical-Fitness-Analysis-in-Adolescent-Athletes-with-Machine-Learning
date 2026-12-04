# Checklist Item 3 (Scaling) — SHAP Table for SVM

XGBoost is almost unaffected by scaling, so its SHAP table cannot show whether scaling matters. This table uses SVM (RBF kernel, scikit-learn defaults), one of the six models in the original paper, which is sensitive to feature scale. SHAP values come from KernelSHAP on the SVM decision function (background: 20 k-means centres of the training data; 200 samples per explanation). Everything else follows the 80/20 baseline (SMOTE on training data only, seed 42).

✓ = same as the paper's Table 3 (which was based on XGBoost), ✗ = different. **Changed** marks pairs whose most important element differs between the two columns.

## Paper-description reconstruction (PDR)

| Sports types | SHAP Value (with scaling) | SHAP Value (no scaling) |
|---|---|---|
| track & field vs football | sargent jump ✗ (22.4%) | standing long jump ✓ (35.8%) **Changed** |
| track & field vs baseball | BMI ✓ (14.3%) | standing long jump ✗ (24.4%) **Changed** |
| track & field vs swimming | sit and reach ✓ (16.5%) | standing long jump ✗ (22.9%) **Changed** |
| track & field vs badminton | standing long jump ✓ (16.1%) | standing long jump ✓ (33.4%) |
| football vs baseball | BMI ✓ (20.4%) | weight(kg) ✗ (15.2%) **Changed** |
| football vs swimming | sit up ✓ (21.0%) | sit up ✓ (21.0%) |
| football vs badminton | sit up ✓ (21.8%) | sit up ✓ (30.9%) |
| baseball vs swimming | sit up ✓ (21.8%) | sit up ✓ (21.4%) |
| baseball vs badminton | sit up ✓ (18.6%) | sit up ✓ (21.6%) |
| swimming vs badminton | side step ✗ (21.9%) | standing long jump ✗ (29.6%) **Changed** |
| **Matches with paper** | **8/10** | **6/10** |
| **Pairs whose top element changed** | | **5/10** |
| **Mean accuracy (%)** | **85.00** | **78.19** |

## Public-notebook reconstruction (PNR)

| Sports types | SHAP Value (with scaling) | SHAP Value (no scaling) |
|---|---|---|
| track & field vs football | standing long jump ✓ (18.3%) | standing long jump ✓ (39.8%) |
| track & field vs baseball | sargent jump ✗ (15.7%) | standing long jump ✗ (24.1%) **Changed** |
| track & field vs swimming | sit and reach ✓ (16.4%) | standing long jump ✗ (18.1%) **Changed** |
| track & field vs badminton | standing long jump ✓ (15.6%) | standing long jump ✓ (34.3%) |
| football vs baseball | BMI ✓ (24.3%) | weight(kg) ✗ (16.0%) **Changed** |
| football vs swimming | sit up ✓ (21.1%) | sit up ✓ (22.6%) |
| football vs badminton | sit up ✓ (25.1%) | sit up ✓ (29.9%) |
| baseball vs swimming | sit up ✓ (23.8%) | sit up ✓ (23.3%) |
| baseball vs badminton | sit up ✓ (19.6%) | sit up ✓ (21.9%) |
| swimming vs badminton | side step ✗ (20.2%) | standing long jump ✗ (32.7%) **Changed** |
| **Matches with paper** | **8/10** | **6/10** |
| **Pairs whose top element changed** | | **4/10** |
| **Mean accuracy (%)** | **86.74** | **77.65** |

Note: KernelSHAP is an approximation and the paper's Table 3 was computed for XGBoost, so matches with the paper are less informative here than the number of pairs whose top element changes when scaling is removed.
