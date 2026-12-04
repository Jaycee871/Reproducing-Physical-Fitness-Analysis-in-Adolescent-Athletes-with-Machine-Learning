"""Build notes/checklist_shap_tables.md: one Table-3-style SHAP table per checklist item.

Each table has three columns: Sports types, SHAP Value (baseline setting) and
SHAP Value (counterexample setting), for both reconstruction protocols.
Inputs come from run_checklist_counterexamples.py (CSV and the older-environment JSON).
"""
import ast
import json
from pathlib import Path

import pandas as pd

RES = Path("reproduction/results")
REPORT = Path("notes/checklist_shap_tables.md")
PAIRS = ["track & field vs football", "track & field vs baseball", "track & field vs swimming",
         "track & field vs badminton", "football vs baseball", "football vs swimming",
         "football vs badminton", "baseball vs swimming", "baseball vs badminton", "swimming vs badminton"]
PAPER = ["standing long jump", "BMI", "sit and reach", "standing long jump", "BMI",
         "sit up", "sit up", "sit up", "sit up", "grip strength (L)"]

df = pd.read_csv(RES / "checklist_counterexamples.csv")
for c in ["pair_shap_top", "pair_shap_pct"]:
    df[c] = df[c].apply(ast.literal_eval)
old = json.loads((RES / "checklist_env_py38_sklearn122.json").read_text())
main_env = json.loads((RES / "checklist_env_main.json").read_text())["env"]


def get(item, change_prefix, protocol):
    r = df[(df["item"].astype(str) == item) & (df["protocol"] == protocol)]
    if change_prefix:
        r = r[r["change"].str.startswith(change_prefix)]
    r = r.iloc[0]
    return r["pair_shap_top"], r["pair_shap_pct"]


def old_env(protocol):
    o = old["result"][protocol]
    return o["shap_tops"], o["shap_pcts"]


# (item, title, baseline column label, counterexample column label, counterexample getter)
ITEMS = [
    ("1", "Data source & sample size", "SHAP Value (original data, 1,434 rows)",
     "SHAP Value (data: every sport 10% fewer, 1,290 rows)", lambda p: get("1", "Remove 10%", p)),
    ("2", "Data split", "SHAP Value (80/20)", "SHAP Value (20/80)", lambda p: get("2", None, p)),
    ("3", "Scaling", "SHAP Value (with scaling)", "SHAP Value (no scaling)", lambda p: get("3", "No scaling", p)),
    ("4", "Class imbalance", "SHAP Value (SMOTE on training data only)",
     "SHAP Value (SMOTE before splitting)", lambda p: get("4", "SMOTE before", p)),
    ("5", "Model & hyperparameters", "SHAP Value (147 trees, depth 8)",
     "SHAP Value (XGBoost default hyperparameters)", lambda p: get("5", "XGBoost default", p)),
    ("6", "Randomness", "SHAP Value (seed 42)", "SHAP Value (seed 1)", lambda p: get("6", None, p)),
    ("8", "Execution environment", "SHAP Value (current packages)",
     "SHAP Value (older packages)", old_env),
]
PROTO = [("PDR", "Paper-description reconstruction"), ("PNR", "Public-notebook reconstruction")]


def cell(top, pct, ref):
    return f"{top} {'✓' if top == ref else '✗'} ({pct}%)"


L = ["# Reproducibility Checklist — SHAP Tables per Item", "",
     "For each checklist item, the table compares the most important physical fitness element per sport pair "
     "(top SHAP value, as in the paper's Table 3) under the baseline setting and under a counterexample setting "
     "where only that item is changed. Everything else follows the 80/20 baseline (147 trees, depth 8, "
     "scaling and SMOTE on training data only, seed 42).", "",
     "✓ = same as the paper's Table 3, ✗ = different. The last row counts matches with the paper.", "",
     f"- Current packages: {main_env}.", f"- Older packages (item 8): {old['env']}.",
     "- Item 7 (metrics & test size) is about how results are evaluated rather than which feature is most important, "
     "so it has no SHAP table; its counterexamples are in the main reproduction (F1 vs accuracy, test size)."]
for item, title, c1, c2, getter in ITEMS:
    L += ["", f"## Item {item}. {title}"]
    for proto, pname in PROTO:
        b_top, b_pct = get("0", None, proto)
        x_top, x_pct = getter(proto)
        L += ["", f"### {pname} ({proto})", "", f"| Sports types | {c1} | {c2} |", "|---|---|---|"]
        for i, name in enumerate(PAIRS):
            L.append(f"| {name} | {cell(b_top[i], b_pct[i], PAPER[i])} | {cell(x_top[i], x_pct[i], PAPER[i])} |")
        nb = sum(t == r for t, r in zip(b_top, PAPER))
        nx = sum(t == r for t, r in zip(x_top, PAPER))
        L.append(f"| **Matches with paper** | **{nb}/10** | **{nx}/10** |")
L += ["", "## Notes", "",
      "- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.",
      "- Item 3: XGBoost is a tree model and is almost unaffected by scaling. The scaling counterexample with scale-sensitive models "
      "(SVM, logistic regression) is in `notes/checklist_item3_scaling_counterexample.md` (accuracy only, because TreeSHAP does not apply to SVM).",
      "- Only one seed per setting is shown except item 6; small differences can also come from randomness."]
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
