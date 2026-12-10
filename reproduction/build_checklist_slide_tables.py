"""Build notes/checklist_slide_tables.md: the counterexample tables used on the slides.

Each table compares the original setting (left) with the counterexample setting (right)
for the same ten sport pairs. A bold cell on the right means the top SHAP element of that
pair changed. Unlike notes/checklist_shap_tables.md, these tables do not mark agreement
with the paper (no check marks, no "Matches with paper" row): the question here is only
whether changing one setting changes the result.
"""
import ast
import json
import re
from pathlib import Path

import pandas as pd

RES = Path("reproduction/results")
REPORT = Path("notes/checklist_slide_tables.md")
PAIRS = ["track & field vs football", "track & field vs baseball", "track & field vs swimming",
         "track & field vs badminton", "football vs baseball", "football vs swimming",
         "football vs badminton", "baseball vs swimming", "baseball vs badminton", "swimming vs badminton"]
PROTO = {"PDR": "Paper-description reconstruction (PDR)", "PNR": "Public-notebook reconstruction (PNR)"}
L = lambda s: ast.literal_eval(s) if isinstance(s, str) else s

cx = pd.read_csv(RES / "checklist_counterexamples.csv")
lv = pd.read_csv(RES / "checklist_item1_sample_size_levels.csv")
svm = pd.read_csv(RES / "checklist_item3_svm_shap_table.csv")
old = json.loads((RES / "checklist_env_py38_sklearn122.json").read_text())["result"]


def from_cx(item, prefix, p):
    r = cx[(cx["item"].astype(str) == item) & (cx["protocol"] == p)]
    if prefix:
        r = r[r["change"].str.startswith(prefix)]
    r = r.iloc[0]
    return L(r["pair_shap_top"]), L(r["pair_shap_pct"])


def from_lv(pct, p):
    r = lv[(lv["removed_pct"] == pct) & (lv["protocol"] == p)].iloc[0]
    return L(r["pair_shap_top"]), L(r["pair_shap_pct"])


def from_svm(p, col):
    d = svm[svm["protocol"] == p].set_index("pair").loc[PAIRS]
    return list(d[f"{col}_shap"]), list(d[f"{col}_shap_pct"])


ITEMS = [
    ("1", "Data source & sample size", "Every sport 50% fewer (716 rows)",
     "SHAP Value (all data, 1,434 rows)", "SHAP Value (50% fewer, 716 rows)",
     lambda p: from_lv(0, p), lambda p: from_lv(50, p)),
    ("2", "Data split", "Train/test 20/80 instead of 80/20",
     "SHAP Value (80/20)", "SHAP Value (20/80)",
     lambda p: from_cx("0", None, p), lambda p: from_cx("2", None, p)),
    ("3", "Scaling", "No scaling (SVM, because XGBoost is almost unaffected by scaling)",
     "SHAP Value (with scaling)", "SHAP Value (no scaling)",
     lambda p: from_svm(p, "scaled"), lambda p: from_svm(p, "unscaled")),
    ("4", "Class imbalance", "SMOTE before splitting",
     "SHAP Value (SMOTE on training data)", "SHAP Value (SMOTE before split)",
     lambda p: from_cx("0", None, p), lambda p: from_cx("4", "SMOTE before", p)),
    ("5", "Model & hyperparameters", "XGBoost default hyperparameters",
     "SHAP Value (147 trees, depth 8)", "SHAP Value (default parameters)",
     lambda p: from_cx("0", None, p), lambda p: from_cx("5", "XGBoost default", p)),
    ("6", "Randomness", "Random seed 1 instead of 42",
     "SHAP Value (seed 42)", "SHAP Value (seed 1)",
     lambda p: from_cx("0", None, p), lambda p: from_cx("6", None, p)),
    ("8", "Execution environment", "Older packages (Python 3.8, scikit-learn 1.2.2, XGBoost 1.7.6)",
     "SHAP Value (current packages)", "SHAP Value (older packages)",
     lambda p: from_cx("0", None, p), lambda p: (old[p]["shap_tops"], old[p]["shap_pcts"])),
]

out = ["# Reproducibility Checklist — Counterexample Tables (slide version)", "",
       "Both columns are our own reruns, not numbers copied from the paper. Left column: the original setting (as in the paper/public code). Right column: the counterexample setting (one change, everything else the same). Each cell is the most important element (top SHAP value) of that sport pair.",
       "A **bold** cell on the right means the most important element (top SHAP value) of that sport pair changed.", ""]
for n, name, change, h1, h2, base, alt in ITEMS:
    out += [f"## Item {n}. {name}", "", f"Change: {change}.", ""]
    for p in PROTO:
        (t1, p1), (t2, p2) = base(p), alt(p)
        changed = sum(a != b for a, b in zip(t1, t2))
        c1 = h1.replace("SHAP Value (", "Original setting (")
        c2 = h2.replace("SHAP Value (", "Counterexample (")
        out += [f"### {PROTO[p]}", "", f"| Sports types | {c1} | {c2} |", "|---|---|---|"]
        for pair, a, x, b, y in zip(PAIRS, t1, p1, t2, p2):
            right = f"{b} ({y:.1f}%)"
            out.append(f"| {pair} | {a} ({x:.1f}%) | {f'**{right}**' if a != b else right} |")
        out += ["", f"Pairs whose most important element changed: {changed} of 10.", ""]
    if n == "6":
        item7 = Path("notes/checklist_item7_metric_tables.md").read_text()
        a = item7.index("### Paper-description reconstruction (PDR)")
        b = item7.index("## B.")
        out += ["## Item 7. Metrics & test size", "",
                "Item 7 is about evaluation, so the columns are accuracy and F1-score (80/20 baseline). "
                "⚠ marks pairs whose accuracy looks good while F1 is low.", "",
                item7[a:b].strip(), ""]

REPORT.write_text("\n".join(out) + "\n")
print("wrote", REPORT)
