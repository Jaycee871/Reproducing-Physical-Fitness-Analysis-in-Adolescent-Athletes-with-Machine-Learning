"""Table 3 style analysis (SHAP value)
for the 10 sport pairs, using a 20% train / 80% test split.

All other settings follow run_10pair_xgboost.py: two protocols, fixed public-notebook
XGBoost configuration, scaling and SMOTE fit on training data only, random_state 42.
SHAP values are computed with XGBoost's built-in TreeSHAP (pred_contribs) on the test set;
each feature's share is its mean |SHAP| divided by the sum over all features.
"""
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

DATASET = Path("original/sports datasets.csv")
REPORT = Path("notes/table3_essential_pf_20train_80test.md")
CSV_OUT = Path("reproduction/results/table3_essential_pf_20train_80test.csv")

TARGET = "sports types"
TEST_SIZE = 0.80
RANDOM_STATE = 42
STABILITY_SEEDS = range(1, 31)

XGB_PARAMS = dict(n_estimators=147, max_depth=8, max_features=0.353969, n_jobs=-1,
                  random_state=RANDOM_STATE, eval_metric="logloss", verbosity=0)

PAIRS = [("track & field", "football"), ("track & field", "baseball"),
         ("track & field", "swimming"), ("track & field", "badminton"),
         ("football", "baseball"), ("football", "swimming"), ("football", "badminton"),
         ("baseball", "swimming"), ("baseball", "badminton"), ("swimming", "badminton")]

# Lee et al. (2024) Table 3 and the SHAP percentages given in its text
PAPER = [
    ("back muscle strength", "standing long jump", "standing long jump", 15.9),
    ("eye hand coordination", "BMI", "BMI", 24.1),
    ("body fat(%FAT)", "sit and reach", "sit and reach", 23.9),
    ("back muscle strength", "standing long jump", "standing long jump", 16.6),
    ("grip strength (avg)", "grip strength (L)", "BMI", 21.6),
    ("grip strength (avg)", "sit up", "sit up", 22.0),
    ("grip strength (avg)", "sit up", "sit up", 20.7),
    ("body fat(%FAT)", "sit up", "sit up", 23.3),
    ("grip strength (avg)", "weight(kg)", "sit up", 26.6),
    ("grip strength (avg)", "grip strength (L)", "grip strength (L)", 20.5),
]

df = pd.read_csv(DATASET)
F = [c for c in df.columns if c != TARGET]
X, y = df[F], df[TARGET]


def split(protocol, a, b, seed, test_size=TEST_SIZE):
    if protocol == "Paper-description":
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
        mtr, mte = ytr.isin([a, b]), yte.isin([a, b])
        return Xtr[mtr], Xte[mte], ytr[mtr], MinMaxScaler(feature_range=(-1, 1))
    d = df[df[TARGET].isin([a, b])]
    Xtr, Xte, ytr, yte = train_test_split(d[F], d[TARGET], test_size=test_size, stratify=d[TARGET], random_state=seed)
    return Xtr, Xte, ytr, StandardScaler()


def analyse(protocol, a, b, seed, test_size=TEST_SIZE):
    Xtr, Xte, ytr, sc = split(protocol, a, b, seed, test_size)
    ytr = ytr.map({a: 0, b: 1}).astype(int)
    Xtr2, Xte2 = sc.fit_transform(Xtr), sc.transform(Xte)
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr2, ytr)
    params = dict(XGB_PARAMS, random_state=seed)
    model = XGBClassifier(**params).fit(Xs, ys)
    contrib = model.get_booster().predict(xgb.DMatrix(Xte2), pred_contribs=True)[:, :-1]
    shap = np.abs(contrib).mean(0)
    shap = shap / shap.sum() * 100
    return dict(shap=F[int(np.argmax(shap))], shap_pct=float(shap.max()), shap_all=shap)


protocols = ["Paper-description", "Public-notebook"]
rows = []
for (a, b), paper in zip(PAIRS, PAPER):
    row = dict(pair=f"{a} vs {b}", paper_shap=paper[2], paper_shap_pct=paper[3])
    for p, key in zip(protocols, ["pd", "nb"]):
        r = analyse(p, a, b, RANDOM_STATE)
        r0 = analyse(p, a, b, RANDOM_STATE, test_size=0.20)
        row.update({f"{key}_8020_shap": r0["shap"], f"{key}_8020_shap_pct": round(r0["shap_pct"], 1),
                    f"{key}_shap": r["shap"], f"{key}_shap_pct": round(r["shap_pct"], 1)})
    rows.append(row)
res = pd.DataFrame(rows)
CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(CSV_OUT, index=False)

# stability of the track & field vs football SHAP result across seeds
a, b = PAIRS[0]
stab = {}
for p in protocols:
    runs = [analyse(p, a, b, s) for s in STABILITY_SEEDS]
    top = Counter(r["shap"] for r in runs)
    mean = np.mean([r["shap_all"] for r in runs], axis=0)
    order = np.argsort(-mean)
    stab[p] = (top, [(F[i], mean[i]) for i in order[:3]])


def mark(v, ref):
    return f"{v} ✓" if v == ref else f"{v} ✗"


L = ["# Table 3 Reproduction — SHAP Value, 80/20 vs 20/80 Train/Test Split", "",
     "This report rebuilds the SHAP value column of the paper's Table 3 (the most important physical fitness element per sport pair) and compares the original **80/20** train/test split with the reversed **20/80** split. All other settings follow `run_10pair_xgboost.py`.", "",
     "## 1. Lee et al. (2024) Table 3 (80/20 split, for reference)", "",
     "| Sports types | SHAP Value |", "|---|---|"]
for _, r in res.iterrows():
    L.append(f"| {r['pair']} | {r['paper_shap']} ({r['paper_shap_pct']}%) |")
for key, name in [("pd", "Paper-description reconstruction"), ("nb", "Public-notebook reconstruction")]:
    L += ["", f"## {2 if key == 'pd' else 3}. {name}", "",
          "✓ = same as the paper, ✗ = different.", "",
          "| Sports types | SHAP Value (80/20) | SHAP Value (20/80) |", "|---|---|---|"]
    for _, r in res.iterrows():
        L.append(f"| {r['pair']} | {mark(r[key+'_8020_shap'], r['paper_shap'])} ({r[key+'_8020_shap_pct']}%) | "
                 f"{mark(r[key+'_shap'], r['paper_shap'])} ({r[key+'_shap_pct']}%) |")
    L.append(f"| **Matches with paper** | **{int((res[key+'_8020_shap'] == res['paper_shap']).sum())}/10** | "
             f"**{int((res[key+'_shap'] == res['paper_shap']).sum())}/10** |")
L += ["", "## 4. Track & field vs football: stability across 30 seeds", "",
      f"Seeds {STABILITY_SEEDS.start}–{STABILITY_SEEDS.stop - 1}; split, SMOTE and XGBoost seeds change together.", "",
      "| Protocol | Times ranked first by SHAP | Top 3 by mean SHAP share |", "|---|---|---|"]
for p in protocols:
    top, best = stab[p]
    L.append(f"| {p} | " + ", ".join(f"{k} {v}/30" for k, v in top.most_common(3)) + " | "
             + ", ".join(f"{k} ({v:.1f}%)" for k, v in best) + " |")
L += ["", "## 5. Method notes", "",
      "- Data: public `sports datasets.csv` (1,434 rows); grip strength L/R/avg are kept as separate features.",
      "- SHAP: XGBoost built-in TreeSHAP (`pred_contribs`) on the test set; share = mean |SHAP| of a feature / sum over all features.",
      "- The paper does not describe exactly how its SHAP percentages were computed, so percentages may differ for methodological reasons.",
      "- The paper used an 80/20 split; this 20/80 variant is a sensitivity check, not a like-for-like replication."]
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
