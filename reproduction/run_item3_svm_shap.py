"""Checklist item 3 (scaling): SHAP table for SVM, with scaling vs no scaling.

XGBoost is almost scale-invariant, so its SHAP table cannot show the effect of scaling.
SVM (one of the six models in the original paper) is scale-sensitive. SHAP values are
computed with KernelSHAP on the SVM decision function (background: 20 k-means centres of
the training data; 200 samples per explanation), on the test set.
Everything else follows the 80/20 baseline (SMOTE on training data only, seed 42).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

DATASET = Path("original/sports datasets.csv")
REPORT = Path("notes/checklist_item3_svm_shap_table.md")
CSV_OUT = Path("reproduction/results/checklist_item3_svm_shap_table.csv")
TARGET = "sports types"
SEED = 42
PAIRS = [("track & field", "football"), ("track & field", "baseball"),
         ("track & field", "swimming"), ("track & field", "badminton"),
         ("football", "baseball"), ("football", "swimming"), ("football", "badminton"),
         ("baseball", "swimming"), ("baseball", "badminton"), ("swimming", "badminton")]
PAPER = ["standing long jump", "BMI", "sit and reach", "standing long jump", "BMI",
         "sit up", "sit up", "sit up", "sit up", "grip strength (L)"]

df = pd.read_csv(DATASET)
F = [c for c in df.columns if c != TARGET]


def run(protocol, a, b, scaling):
    if protocol == "PDR":
        Xtr, Xte, ytr, yte = train_test_split(df[F], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED)
        mtr, mte = ytr.isin([a, b]), yte.isin([a, b])
        Xtr, Xte, ytr, yte = Xtr[mtr], Xte[mte], ytr[mtr], yte[mte]
    else:
        d = df[df[TARGET].isin([a, b])]
        Xtr, Xte, ytr, yte = train_test_split(d[F], d[TARGET], test_size=0.2, stratify=d[TARGET], random_state=SEED)
    ytr = (ytr == b).astype(int).values
    yte = (yte == b).astype(int).values
    if scaling:
        sc = MinMaxScaler((-1, 1)) if protocol == "PDR" else StandardScaler()
        Xtr, Xte = sc.fit_transform(Xtr), sc.transform(Xte)
    else:
        Xtr, Xte = Xtr.values.astype(float), Xte.values.astype(float)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
    m = SVC(random_state=SEED).fit(Xs, ys)
    acc = accuracy_score(yte, m.predict(Xte)) * 100
    bg = shap.kmeans(Xs, 20)
    ex = shap.KernelExplainer(m.decision_function, bg)
    sv = ex.shap_values(Xte, nsamples=200, silent=True)
    imp = np.abs(sv).mean(0)
    imp = imp / imp.sum() * 100
    return F[int(np.argmax(imp))], float(imp.max()), acc


np.random.seed(SEED)
rows = []
for p in ["PDR", "PNR"]:
    for (a, b), ref in zip(PAIRS, PAPER):
        r = dict(protocol=p, pair=f"{a} vs {b}", paper_shap=ref)
        for tag, sc in [("scaled", True), ("unscaled", False)]:
            top, pct, acc = run(p, a, b, sc)
            r.update({f"{tag}_shap": top, f"{tag}_shap_pct": round(pct, 1), f"{tag}_accuracy": round(acc, 2)})
        rows.append(r)
        print(p, r["pair"], r["scaled_shap"], "|", r["unscaled_shap"], flush=True)
res = pd.DataFrame(rows)
CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(CSV_OUT, index=False)


def cell(t, pct, ref):
    return f"{t} {'✓' if t == ref else '✗'} ({pct}%)"


L = ["# Checklist Item 3 (Scaling) — SHAP Table for SVM", "",
     "XGBoost is almost unaffected by scaling, so its SHAP table cannot show whether scaling matters. "
     "This table uses SVM (RBF kernel, scikit-learn defaults), one of the six models in the original paper, which is sensitive to feature scale. "
     "SHAP values come from KernelSHAP on the SVM decision function (background: 20 k-means centres of the training data; 200 samples per explanation). "
     "Everything else follows the 80/20 baseline (SMOTE on training data only, seed 42).", "",
     "✓ = same as the paper's Table 3 (which was based on XGBoost), ✗ = different. "
     "**Changed** marks pairs whose most important element differs between the two columns."]
for p, name in [("PDR", "Paper-description reconstruction (PDR)"), ("PNR", "Public-notebook reconstruction (PNR)")]:
    t = res[res.protocol == p]
    L += ["", f"## {name}", "", "| Sports types | SHAP Value (with scaling) | SHAP Value (no scaling) |", "|---|---|---|"]
    for _, r in t.iterrows():
        ch = " **Changed**" if r.scaled_shap != r.unscaled_shap else ""
        L.append(f"| {r.pair} | {cell(r.scaled_shap, r.scaled_shap_pct, r.paper_shap)} | {cell(r.unscaled_shap, r.unscaled_shap_pct, r.paper_shap)}{ch} |")
    L.append(f"| **Matches with paper** | **{int((t.scaled_shap == t.paper_shap).sum())}/10** | **{int((t.unscaled_shap == t.paper_shap).sum())}/10** |")
    L.append(f"| **Pairs whose top element changed** | | **{int((t.scaled_shap != t.unscaled_shap).sum())}/10** |")
    L.append(f"| **Mean accuracy (%)** | **{t.scaled_accuracy.mean():.2f}** | **{t.unscaled_accuracy.mean():.2f}** |")
L += ["", "Note: KernelSHAP is an approximation and the paper's Table 3 was computed for XGBoost, so matches with the paper are less informative here than the number of pairs whose top element changes when scaling is removed."]
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[-40:]))
