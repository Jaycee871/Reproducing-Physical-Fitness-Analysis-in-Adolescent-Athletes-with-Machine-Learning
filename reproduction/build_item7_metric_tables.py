"""Build notes/checklist_item7_metric_tables.md for checklist item 7 (metrics & test size).

Item 7 is about how results are evaluated, so instead of SHAP it uses the same
three-column layout to show (A) accuracy vs F1-score of the same models and
(B) test-set size vs how much one wrong prediction moves accuracy.
Input: reproduction/results/xgboost_10pair_results.csv (80/20 baseline).
F1 uses the second sport of each pair as the positive class.
"""
from pathlib import Path

import pandas as pd

SRC = Path("reproduction/results/xgboost_10pair_results.csv")
REPORT = Path("notes/checklist_item7_metric_tables.md")
df = pd.read_csv(SRC)
PROTO = [("paper_protocol", "Paper-description reconstruction (PDR)"),
         ("notebook_protocol", "Public-notebook reconstruction (PNR)")]

L = ["# Checklist Item 7. Metrics & Test Size", "",
     "Item 7 is about how results are evaluated rather than which physical fitness element is most important, "
     "so it uses the same three-column layout with evaluation results instead of SHAP values. "
     "All numbers come from the 80/20 baseline (`reproduction/results/xgboost_10pair_results.csv`). "
     "F1-score uses the second sport of each pair as the positive class.", "",
     "## A. Accuracy vs F1-score", "",
     "If only accuracy is reported, imbalanced pairs look good even when the smaller class is often missed. "
     "Pairs with a gap of 25 points or more between accuracy (%) and F1 × 100 are marked ⚠."]
for key, name in PROTO:
    L += ["", f"### {name}", "", "| Sports types | Accuracy (%) | F1-score |", "|---|---|---|"]
    for _, r in df.iterrows():
        acc, f1 = r[f"{key}_accuracy_pct"], r[f"{key}_f1"]
        flag = " ⚠" if acc - f1 * 100 >= 25 else ""
        L.append(f"| {r['pair']} | {acc:.2f} | {f1:.2f}{flag} |")
    L.append(f"| **Mean** | **{df[f'{key}_accuracy_pct'].mean():.2f}** | **{df[f'{key}_f1'].mean():.2f}** |")
L += ["", "## B. Test-set size", "",
      "With few test rows, a single wrong prediction moves accuracy by several points, "
      "so a difference between two results can be only one or two predictions."]
for key, name in PROTO:
    L += ["", f"### {name}", "", "| Sports types | Test rows | One wrong prediction changes accuracy by (points) |", "|---|---|---|"]
    for _, r in df.iterrows():
        n = int(r[f"{key}_test_rows"])
        L.append(f"| {r['pair']} | {n} | {100 / n:.2f} |")
L += ["", "## What this shows", "",
      "- Football vs badminton reaches about 88–92% accuracy, but F1 is only 0.44–0.50: the model finds about half of the badminton players. "
      "Reporting accuracy alone would hide this, so the metrics (and the positive class for F1) must be stated.",
      "- Swimming vs badminton has only 33–34 test rows, so one wrong prediction changes accuracy by about 3 points; "
      "the test-set size must be reported so readers can judge whether a difference is meaningful."]
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
