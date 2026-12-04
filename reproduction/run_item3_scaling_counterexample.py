"""Checklist item 3 (scaling) counterexample with scale-sensitive models.

XGBoost is almost unaffected by scaling, so this experiment repeats the scaling
counterexample with two models that the original paper also used and that are
sensitive to feature scale: SVM and logistic regression (XGBoost kept for reference).

Scenarios (everything else as the 80/20 baseline, SMOTE on training data only, seed 42):
  A  protocol's own scaling, fit on training data only (correct)
  B  no scaling
  C  the other scaling method (PDR: standardisation, PNR: [-1, 1]), fit on training data only
  D  protocol's own scaling, fit on all rows including the test set (leakage)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATASET = Path("original/sports datasets.csv")
REPORT = Path("notes/checklist_item3_scaling_counterexample.md")
CSV_OUT = Path("reproduction/results/checklist_item3_scaling_counterexample.csv")
TARGET = "sports types"
SEED = 42
PAIRS = [("track & field", "football"), ("track & field", "baseball"),
         ("track & field", "swimming"), ("track & field", "badminton"),
         ("football", "baseball"), ("football", "swimming"), ("football", "badminton"),
         ("baseball", "swimming"), ("baseball", "badminton"), ("swimming", "badminton")]
MODELS = {
    "SVM": lambda: SVC(random_state=SEED),
    "Logistic regression": lambda: LogisticRegression(max_iter=5000, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(n_estimators=147, max_depth=8, max_features=0.353969, n_jobs=-1,
                                     random_state=SEED, eval_metric="logloss", verbosity=0),
}
SCEN = {"A": "Own scaling, training data only (correct)", "B": "No scaling",
        "C": "Other scaling method, training data only", "D": "Own scaling fit on all rows (leakage)"}

df = pd.read_csv(DATASET)
F = [c for c in df.columns if c != TARGET]


def scaler(protocol, scen):
    own = "minmax" if protocol == "PDR" else "standard"
    kind = {"A": own, "D": own, "C": "standard" if own == "minmax" else "minmax", "B": None}[scen]
    return None if kind is None else (MinMaxScaler((-1, 1)) if kind == "minmax" else StandardScaler())


def run(model, protocol, scen, a, b):
    if protocol == "PDR":
        Xtr, Xte, ytr, yte = train_test_split(df[F], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED)
        mtr, mte = ytr.isin([a, b]), yte.isin([a, b])
        Xtr, Xte, ytr, yte = Xtr[mtr], Xte[mte], ytr[mtr], yte[mte]
        src = df[F]
    else:
        d = df[df[TARGET].isin([a, b])]
        Xtr, Xte, ytr, yte = train_test_split(d[F], d[TARGET], test_size=0.2, stratify=d[TARGET], random_state=SEED)
        src = d[F]
    ytr = (ytr == b).astype(int).values
    yte = (yte == b).astype(int).values
    sc = scaler(protocol, scen)
    if sc is None:
        Xtr, Xte = Xtr.values, Xte.values
    else:
        sc.fit(src if scen == "D" else Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
    m = MODELS[model]().fit(Xs, ys)
    return accuracy_score(yte, m.predict(Xte)) * 100


rows = []
for model in MODELS:
    for p in ["PDR", "PNR"]:
        for s in SCEN:
            accs = [run(model, p, s, a, b) for a, b in PAIRS]
            rows.append(dict(model=model, protocol=p, scenario=s, description=SCEN[s],
                             mean_accuracy=round(np.mean(accs), 2), pair_accuracies=[round(x, 2) for x in accs]))
            print(model, p, s, round(np.mean(accs), 2), flush=True)
res = pd.DataFrame(rows)
CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(CSV_OUT, index=False)

names = [f"{a} vs {b}" for a, b in PAIRS]
L = ["# Checklist Item 3 (Scaling) — Counterexample with Scale-Sensitive Models", "",
     "XGBoost is almost unaffected by feature scaling (see `notes/checklist_counterexamples.md`). "
     "This experiment repeats the scaling counterexample with SVM (RBF kernel, scikit-learn defaults) and logistic regression, "
     "two of the six models used in the original paper, which are sensitive to feature scale. XGBoost is kept for reference.", "",
     "Everything else follows the 80/20 baseline (SMOTE on training data only, seed 42).", "",
     "| Scenario | Meaning |", "|---|---|"]
for k, v in SCEN.items():
    L.append(f"| {k} | {v} |")
L += ["", "PDR's own scaling is [-1, 1] (paper description); PNR's own scaling is standardisation (public notebook).", "",
      "## 1. Mean accuracy over the 10 sport pairs (%)", "",
      "| Model | Protocol | A (correct) | B no scaling | C other method | D leakage | Largest single-pair Δ vs A |", "|---|---|---|---|---|---|---|"]
for model in MODELS:
    for p in ["PDR", "PNR"]:
        r = {s: res[(res.model == model) & (res.protocol == p) & (res.scenario == s)].iloc[0] for s in SCEN}
        a = r["A"]
        cells = [f"{a.mean_accuracy:.2f}"] + [f"{r[s].mean_accuracy:.2f} ({r[s].mean_accuracy - a.mean_accuracy:+.2f})" for s in "BCD"]
        mx = max(max(abs(x - y) for x, y in zip(r[s].pair_accuracies, a.pair_accuracies)) for s in "BCD")
        L.append(f"| {model} | {p} | " + " | ".join(cells) + f" | {mx:.2f} |")
L += ["", "## 2. Accuracy per sport pair (%)", "", "| Model | Protocol | Scenario | " + " | ".join(names) + " |",
      "|---|---|---|" + "---|" * len(names)]
for _, r in res.iterrows():
    L.append(f"| {r.model} | {r.protocol} | {r.scenario} | " + " | ".join(f"{x:.2f}" for x in r.pair_accuracies) + " |")
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")  # section 3 (interpretation) is appended by hand
print("\n".join(L[:30]))
