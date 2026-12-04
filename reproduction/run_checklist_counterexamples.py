"""Counterexample experiments for the reproducibility checklist.

For each checklist item, one setting is deliberately changed (or done the wrong way)
while everything else stays at the baseline (80/20 split, fixed public-notebook XGBoost
configuration, scaling and SMOTE fit on training data only, random_state 42).
If the result moves, the item has to be disclosed for others to reproduce the study.

Outputs per scenario and protocol: mean 10-pair accuracy, mean AUROC, the number of
sport pairs whose top SHAP feature matches the paper's Table 3, and the top SHAP
feature for track & field vs football.

Run with:  python reproduction/run_checklist_counterexamples.py [--env-only]
--env-only runs just the baseline (used for the execution-environment item, item 8,
by running the same script under different package versions).
"""
import sys
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import imblearn
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBClassifier

DATASET = Path("original/sports datasets.csv")
REPORT = Path("notes/checklist_counterexamples.md")
CSV_OUT = Path("reproduction/results/checklist_counterexamples.csv")

TARGET = "sports types"
SEED = 42
BASE_PARAMS = dict(n_estimators=147, max_depth=8, max_features=0.353969, n_jobs=-1,
                   random_state=SEED, eval_metric="logloss", verbosity=0)
DEFAULT_PARAMS = dict(n_jobs=-1, random_state=SEED, eval_metric="logloss", verbosity=0)

PAIRS = [("track & field", "football"), ("track & field", "baseball"),
         ("track & field", "swimming"), ("track & field", "badminton"),
         ("football", "baseball"), ("football", "swimming"), ("football", "badminton"),
         ("baseball", "swimming"), ("baseball", "badminton"), ("swimming", "badminton")]
PAPER_SHAP = ["standing long jump", "BMI", "sit and reach", "standing long jump", "BMI",
              "sit up", "sit up", "sit up", "sit up", "grip strength (L)"]
PAPER_ACC = 90.15
PROTOCOLS = ["PDR", "PNR"]  # PDR = paper description, PNR = public notebook

FULL = pd.read_csv(DATASET)
F = [c for c in FULL.columns if c != TARGET]


def make_scaler(protocol):
    return MinMaxScaler(feature_range=(-1, 1)) if protocol == "PDR" else StandardScaler()


def run_pair(protocol, a, b, df, test_size=0.20, scaler_fit="train", smote="train", params="base", seed=SEED, scaling=True):
    rng = seed
    sc = make_scaler(protocol) if scaling else None
    if smote == "before_split":
        # wrong order: oversample first, then split (synthetic rows can reach the test set)
        d = df[df[TARGET].isin([a, b])] if protocol == "PNR" else df
        Xall = sc.fit_transform(d[F]); yall = d[TARGET].values
        Xs, ys = SMOTE(random_state=rng).fit_resample(Xall, yall)
        Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=test_size, stratify=ys, random_state=rng)
        if protocol == "PDR":
            mtr, mte = np.isin(ytr, [a, b]), np.isin(yte, [a, b])
            Xtr, Xte, ytr, yte = Xtr[mtr], Xte[mte], ytr[mtr], yte[mte]
        ytr = (ytr == b).astype(int); yte = (yte == b).astype(int)
        Xfit, yfit = Xtr, ytr
    else:
        if protocol == "PDR":
            Xtr, Xte, ytr, yte = train_test_split(df[F], df[TARGET], test_size=test_size, stratify=df[TARGET], random_state=rng)
            mtr, mte = ytr.isin([a, b]), yte.isin([a, b])
            Xtr, Xte, ytr, yte = Xtr[mtr], Xte[mte], ytr[mtr], yte[mte]
            scale_src = df[F]
        else:
            d = df[df[TARGET].isin([a, b])]
            Xtr, Xte, ytr, yte = train_test_split(d[F], d[TARGET], test_size=test_size, stratify=d[TARGET], random_state=rng)
            scale_src = d[F]
        ytr = (ytr == b).astype(int).values; yte = (yte == b).astype(int).values
        if sc is None:  # no scaling
            Xtr, Xte = Xtr.values, Xte.values
        else:
            if scaler_fit == "all":  # wrong: scaling parameters include the test rows
                sc.fit(scale_src)
            else:
                sc.fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        if smote == "train":
            Xfit, yfit = SMOTE(random_state=rng).fit_resample(Xtr, ytr)
        else:  # no oversampling
            Xfit, yfit = Xtr, ytr

    if params == "base":
        model = XGBClassifier(**dict(BASE_PARAMS, random_state=rng)).fit(Xfit, yfit)
    elif params == "default":
        model = XGBClassifier(**dict(DEFAULT_PARAMS, random_state=rng)).fit(Xfit, yfit)
    else:  # re-tune: 5-fold CV random search on the training data
        space = {"n_estimators": list(range(50, 501, 10)), "max_depth": list(range(2, 11)),
                 "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], "subsample": [0.6, 0.8, 1.0],
                 "colsample_bytree": [0.6, 0.8, 1.0]}
        search = RandomizedSearchCV(XGBClassifier(**DEFAULT_PARAMS), space, n_iter=20, scoring="accuracy",
                                    cv=StratifiedKFold(5, shuffle=True, random_state=rng), random_state=rng, n_jobs=1)
        model = search.fit(Xfit, yfit).best_estimator_

    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:, 1]
    contrib = model.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]
    shap = np.abs(contrib).mean(0)
    shap = shap / shap.sum() * 100
    return dict(acc=accuracy_score(yte, pred) * 100, auc=roc_auc_score(yte, prob),
                shap_top=F[int(np.argmax(shap))], shap_pct=float(shap.max()), n_test=len(yte))


def run_scenario(df, **kw):
    out = {}
    for p in PROTOCOLS:
        rs = [run_pair(p, a, b, df, **kw) for a, b in PAIRS]
        out[p] = dict(acc=np.mean([r["acc"] for r in rs]), auc=np.mean([r["auc"] for r in rs]),
                      shap_match=sum(r["shap_top"] == s for r, s in zip(rs, PAPER_SHAP)),
                      tf_fb=f'{rs[0]["shap_top"]} ({rs[0]["shap_pct"]:.1f}%)',
                      pairs=[round(r["acc"], 2) for r in rs],
                      shap_tops=[r["shap_top"] for r in rs], shap_pcts=[round(r["shap_pct"], 1) for r in rs])
    return out


def drop_rows(df, sport=None, n=None, frac=None):
    rng = np.random.RandomState(SEED)
    if sport is not None:
        idx = rng.choice(df.index[df[TARGET] == sport], size=n, replace=False)
        return df.drop(idx)
    keep = [g.sample(frac=1 - frac, random_state=SEED) for _, g in df.groupby(TARGET)]
    return pd.concat(keep).sort_index()


env = f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, imbalanced-learn {imblearn.__version__}, XGBoost {xgb.__version__}"

if "--env-only" in sys.argv:
    print(json.dumps(dict(env=env, result=run_scenario(FULL)), default=float))
    sys.exit()

SCENARIOS = [
    ("0", "Baseline (as reported in the paper and slides)", "—", dict(df=FULL)),
    ("1", "Data source & sample size", "Remove 6 baseball rows (1,428 rows, matching the paper's split counts)", dict(df=drop_rows(FULL, "baseball", 6))),
    ("1", "Data source & sample size", "Remove 10% of every sport (1,290 rows)", dict(df=drop_rows(FULL, frac=0.10))),
    ("2", "Data split", "Train/test 20/80 instead of 80/20", dict(df=FULL, test_size=0.80)),
    ("3", "Scaling", "Fit scaler on all rows incl. test set (leakage)", dict(df=FULL, scaler_fit="all")),
    ("4", "Class imbalance", "No SMOTE", dict(df=FULL, smote="none")),
    ("4", "Class imbalance", "SMOTE before splitting (leakage)", dict(df=FULL, smote="before_split")),
    ("5", "Model & hyperparameters", "XGBoost default hyperparameters", dict(df=FULL, params="default")),
    ("5", "Model & hyperparameters", "Re-tuned by 5-fold CV random search (20 draws)", dict(df=FULL, params="search")),
    ("3", "Scaling", "No scaling", dict(df=FULL, scaling=False)),
    ("6", "Randomness", "Random seed 1 instead of 42", dict(df=FULL, seed=1)),
]

rows = []
for item, name, change, kw in SCENARIOS:
    df = kw.pop("df")
    r = run_scenario(df, **kw)
    for p in PROTOCOLS:
        rows.append(dict(item=item, checklist_item=name, change=change, protocol=p, rows=len(df),
                         mean_accuracy=round(r[p]["acc"], 2), mean_auroc=round(r[p]["auc"], 3),
                         shap_matches_paper=r[p]["shap_match"], tf_vs_fb_top_shap=r[p]["tf_fb"],
                         pair_accuracies=r[p]["pairs"], pair_shap_top=r[p]["shap_tops"], pair_shap_pct=r[p]["shap_pcts"]))
    print(item, change, {p: (round(r[p]["acc"], 2), r[p]["shap_match"], r[p]["tf_fb"]) for p in PROTOCOLS}, flush=True)

res = pd.DataFrame(rows)
CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(CSV_OUT, index=False)
Path("reproduction/results/checklist_env_main.json").write_text(json.dumps(dict(env=env)))
