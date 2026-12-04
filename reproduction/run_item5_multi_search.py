"""Checklist item 5 (hyperparameters): SHAP table with re-tuning by 10 independent searches.

The paper tuned XGBoost by cross-validated random search but did not report the final
hyperparameters, so anyone reproducing it has to search again and may end up with
different values. Here 10 independent random searches (search seeds 1-10, i.e. 10
"different researchers") replace the fixed 147 trees / depth 8. The data split, scaling
and SMOTE stay at the 80/20 baseline with seed 42, so only the hyperparameters change.
All 10 searches are reported.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBClassifier

DATASET = Path("original/sports datasets.csv")
REPORT = Path("notes/checklist_item5_multi_search_shap_table.md")
CSV_OUT = Path("reproduction/results/checklist_item5_multi_search.csv")
TARGET = "sports types"
SEED = 42
SEARCH_SEEDS = range(1, 11)
PAIRS = [("track & field", "football"), ("track & field", "baseball"),
         ("track & field", "swimming"), ("track & field", "badminton"),
         ("football", "baseball"), ("football", "swimming"), ("football", "badminton"),
         ("baseball", "swimming"), ("baseball", "badminton"), ("swimming", "badminton")]
PAPER = ["standing long jump", "BMI", "sit and reach", "standing long jump", "BMI",
         "sit up", "sit up", "sit up", "sit up", "grip strength (L)"]
SPACE = {"n_estimators": list(range(50, 501, 10)), "max_depth": list(range(2, 11)),
         "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], "subsample": [0.6, 0.8, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0]}
BASE = dict(n_estimators=147, max_depth=8, max_features=0.353969, n_jobs=1,
            random_state=SEED, eval_metric="logloss", verbosity=0)

df = pd.read_csv(DATASET)
F = [c for c in df.columns if c != TARGET]


def data(protocol, a, b):
    if protocol == "PDR":
        Xtr, Xte, ytr, yte = train_test_split(df[F], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED)
        mtr, mte = ytr.isin([a, b]), yte.isin([a, b])
        Xtr, Xte, ytr, yte = Xtr[mtr], Xte[mte], ytr[mtr], yte[mte]
        sc = MinMaxScaler((-1, 1))
    else:
        d = df[df[TARGET].isin([a, b])]
        Xtr, Xte, ytr, yte = train_test_split(d[F], d[TARGET], test_size=0.2, stratify=d[TARGET], random_state=SEED)
        sc = StandardScaler()
    ytr = (ytr == b).astype(int).values
    Xtr, Xte = sc.fit_transform(Xtr), sc.transform(Xte)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
    return Xs, ys, Xte


def top_shap(model, Xte):
    c = model.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]
    imp = np.abs(c).mean(0)
    imp = imp / imp.sum() * 100
    return F[int(np.argmax(imp))], float(imp.max())


rows = []
for p in ["PDR", "PNR"]:
    for (a, b), ref in zip(PAIRS, PAPER):
        Xs, ys, Xte = data(p, a, b)
        base_top, base_pct = top_shap(XGBClassifier(**BASE).fit(Xs, ys), Xte)
        for s in SEARCH_SEEDS:
            search = RandomizedSearchCV(
                XGBClassifier(n_jobs=1, random_state=SEED, eval_metric="logloss", verbosity=0), SPACE,
                n_iter=20, scoring="accuracy", cv=StratifiedKFold(5, shuffle=True, random_state=s),
                random_state=s, n_jobs=-1)
            best = search.fit(Xs, ys)
            top, pct = top_shap(best.best_estimator_, Xte)
            rows.append(dict(protocol=p, pair=f"{a} vs {b}", paper_shap=ref, base_shap=base_top,
                             base_shap_pct=round(base_pct, 1), search_seed=s, params=str(best.best_params_),
                             shap=top, shap_pct=round(pct, 1)))
        print(p, a, b, flush=True)
res = pd.DataFrame(rows)
CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(CSV_OUT, index=False)

L = ["# Checklist Item 5 (Hyperparameters) — SHAP Table with 10 Independent Re-tunings", "",
     "The paper tuned XGBoost by cross-validated random search but did not report the final hyperparameters, "
     "so a reproducer has to search again. Here 10 independent random searches (search seeds 1–10, 20 draws each, "
     "5-fold stratified CV) stand for 10 different researchers. Split, scaling and SMOTE stay at the 80/20 baseline "
     "with seed 42, so only the hyperparameters change. All 10 searches are reported.", "",
     "Search space: n_estimators 50–500, max_depth 2–10, learning_rate 0.01–0.3, subsample and colsample_bytree 0.6–1.0.", "",
     "✓ = same as the paper's Table 3, ✗ = different."]
for p, name in [("PDR", "Paper-description reconstruction (PDR)"), ("PNR", "Public-notebook reconstruction (PNR)")]:
    t = res[res.protocol == p]
    L += ["", f"## {name}", "",
          "| Sports types | SHAP Value (147 trees, depth 8) | SHAP Value (re-tuned by 10 searches: most frequent top element, and how many of 10 differ from the 147/8 result) |",
          "|---|---|---|"]
    base_match = 0
    for pair in t.pair.unique():
        g = t[t.pair == pair]
        ref, bt, bp = g.paper_shap.iloc[0], g.base_shap.iloc[0], g.base_shap_pct.iloc[0]
        base_match += bt == ref
        cnt = Counter(g.shap)
        mode, k = cnt.most_common(1)[0]
        diff = int((g.shap != bt).sum())
        others = ", ".join(f"{f} {n}" for f, n in cnt.most_common() if f != mode)
        L.append(f"| {pair} | {bt} {'✓' if bt == ref else '✗'} ({bp}%) | {mode} {'✓' if mode == ref else '✗'} ({k}/10)"
                 + (f"; also {others}" if others else "") + f" — **{diff}/10 differ** |")
    per = t.groupby("search_seed").apply(lambda g: int((g.shap == g.paper_shap).sum()))
    rng = f"{per.min()}/10" if per.min() == per.max() else f"{per.min()}–{per.max()}/10"
    L.append(f"| **Matches with paper** | **{base_match}/10** | **{rng} in every search** |" if per.min() == per.max()
             else f"| **Matches with paper** | **{base_match}/10** | **{rng} across the 10 searches** |")
    L += ["", f"Matches with paper for each search (seed 1–10): {', '.join(str(v) for v in per.values)}."]
REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
