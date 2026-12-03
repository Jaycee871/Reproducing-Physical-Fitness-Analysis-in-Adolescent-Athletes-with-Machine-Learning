"""Build notes/checklist_counterexamples.md from the counterexample results.

Inputs:
  reproduction/results/checklist_counterexamples.csv      (run_checklist_counterexamples.py)
  reproduction/results/checklist_env_main.json            (package versions of that run)
  reproduction/results/checklist_env_py38_sklearn122.json (baseline re-run under older packages:
      python run_checklist_counterexamples.py --env-only, in a Python 3.8 environment with
      scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6)
"""
import ast
import json
from pathlib import Path

import pandas as pd

RES = Path("reproduction/results")
REPORT = Path("notes/checklist_counterexamples.md")
PAIRS = ["track & field vs football", "track & field vs baseball", "track & field vs swimming",
         "track & field vs badminton", "football vs baseball", "football vs swimming",
         "football vs badminton", "baseball vs swimming", "baseball vs badminton", "swimming vs badminton"]

df = pd.read_csv(RES / "checklist_counterexamples.csv")
df["pair_accuracies"] = df["pair_accuracies"].apply(ast.literal_eval)
main_env = json.loads((RES / "checklist_env_main.json").read_text())["env"]
old = json.loads((RES / "checklist_env_py38_sklearn122.json").read_text())

base = {p: df[(df["item"].astype(str) == "0") & (df["protocol"] == p)].iloc[0] for p in ["PDR", "PNR"]}

rows = []
for _, r in df.iterrows():
    rows.append(dict(item=str(r["item"]), name=r["checklist_item"], change=r["change"], p=r["protocol"],
                     acc=r["mean_accuracy"], auc=r["mean_auroc"], shap=r["shap_matches_paper"],
                     tf=r["tf_vs_fb_top_shap"], pairs=r["pair_accuracies"]))
for p in ["PDR", "PNR"]:
    o = old["result"][p]
    rows.append(dict(item="8", name="Execution environment", change=f"Older packages: {old['env']}", p=p,
                     acc=round(o["acc"], 2), auc=round(o["auc"], 3), shap=o["shap_match"], tf=o["tf_fb"], pairs=o["pairs"]))


def delta(r):
    b = base[r["p"]]
    d = r["acc"] - b["mean_accuracy"]
    mx = max(abs(x - y) for x, y in zip(r["pairs"], b["pair_accuracies"]))
    return d, mx


L = ["# Reproducibility Checklist — Counterexample Experiments", "",
     "Each experiment changes **one** checklist item on purpose (or does it the wrong way) and keeps everything else at the baseline: "
     "80/20 split, fixed public-notebook XGBoost configuration (147 trees, depth 8), scaling and SMOTE fit on training data only, random_state 42. "
     "If the result changes, a reader who does not know that detail cannot reproduce the reported numbers — which is why the item must be disclosed.", "",
     "- **PDR** = paper-description reconstruction (five-sport split first, scaling to [-1, 1]).",
     "- **PNR** = public-notebook reconstruction (pair selected first, standardisation).",
     "- **SHAP matches** = number of the 10 sport pairs whose top SHAP feature equals the paper's Table 3.",
     f"- Main run environment: {main_env}.", "",
     "## 1. Summary", "",
     "| Item | Counterexample | Protocol | Mean accuracy (%) | Δ vs baseline | Largest single-pair Δ | Mean AUROC | SHAP matches | Track & field vs football (top SHAP) |",
     "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r["item"] == "0":
        L.append(f"| — | **Baseline** | {r['p']} | {r['acc']:.2f} | — | — | {r['auc']:.3f} | {r['shap']}/10 | {r['tf']} |")
    else:
        d, mx = delta(r)
        L.append(f"| {r['item']} {r['name']} | {r['change']} | {r['p']} | {r['acc']:.2f} | {d:+.2f} | {mx:.2f} | {r['auc']:.3f} | {r['shap']}/10 | {r['tf']} |")

L += ["", "## 2. Accuracy per sport pair (%)", "",
      "| Scenario | Protocol | " + " | ".join(PAIRS) + " |", "|---|---|" + "---|" * len(PAIRS)]
for r in rows:
    lab = "Baseline" if r["item"] == "0" else f"{r['item']}: {r['change']}"
    L.append(f"| {lab} | {r['p']} | " + " | ".join(f"{x:.2f}" for x in r["pairs"]) + " |")

L += ["", "## 3. What each counterexample shows", "",
      "- **Item 1 – Data source & sample size.** Dropping 6 baseball rows (the gap between the public file and the paper's split counts) or 10% of every sport moves single-pair accuracy by up to about 10 points. Part of this is because a different row set changes which athletes fall into the test set, so the exact data version and per-class counts must be stated for anyone to obtain the same split.",
      "- **Item 2 – Data split.** Reversing the ratio to 20/80 lowers mean accuracy by about 4–6 points and reduces SHAP agreement with the paper (see `notes/table3_essential_pf_20train_80test.md`). Split order is covered in the main reproduction (2.17-point difference).",
      "- **Item 3 – Scaling.** Fitting the scaler on all rows (leakage) changes the numbers only slightly here, because tree models are almost scale-invariant; the effect enters through SMOTE's distance calculation. The item still matters for distance-based models and for exact replication.",
      "- **Item 4 – Class imbalance.** Applying SMOTE before splitting lets synthetic rows reach the test set and inflates mean accuracy by several points — the largest effect of all counterexamples. Skipping SMOTE also changes the results.",
      "- **Item 5 – Hyperparameters.** Using default parameters or re-tuning by random search leaves the mean nearly unchanged but moves single pairs by 3–6 points, so the final hyperparameters must be reported to obtain the same per-pair results.",
      "- **Item 6 – Randomness.** Covered in the main reproduction: one run (seed 42) shows a 1.98-point PDR–PNR gap, which shrinks to 0.28 over seeds 1–30.",
      "- **Item 7 – Metrics & test size.** Covered in the main reproduction: football vs badminton reaches about 90% accuracy but F1 ≈ 0.5; with 33–34 test rows one error moves accuracy by about 3 points.",
      "- **Item 8 – Execution environment.** Re-running the identical baseline code under older packages (close to the paper's Python 3.7 / scikit-learn 1.2) gives different numbers from the same code and seed (single pairs differ by up to about 3 points), so package versions must be recorded.", "",
      "## 4. Notes", "",
      "- All counterexamples use seed 42 only; differences of about 1 point are within the seed-to-seed variation reported for item 6 (SD 0.87–1.38).",
      "- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.",
      "- Random search space: n_estimators 50–500, max_depth 2–10, learning_rate 0.01–0.3, subsample and colsample_bytree 0.6–1.0; 20 draws, 5-fold stratified CV."]
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[:40]))
