"""Checklist item 1 (data source & sample size): remove 10%, 20%, 30%, 50% and 80% of
every sport and compare the top SHAP element of each sport pair with the full data.

Everything else follows the counterexample baseline in run_checklist_counterexamples.py
(80/20 split, fixed XGBoost configuration, scaling and SMOTE on training data only, seed 42).
Output: reproduction/results/checklist_item1_sample_size_levels.csv
"""
from pathlib import Path

import pandas as pd

SRC = Path("reproduction/run_checklist_counterexamples.py").read_text().split("\nenv = ")[0]
exec(SRC)  # reuse FULL, PAIRS, PROTOCOLS, drop_rows and run_scenario

rows, base = [], {}
for frac in [0, 0.10, 0.20, 0.30, 0.50, 0.80]:
    df = FULL if frac == 0 else drop_rows(FULL, frac=frac)
    r = run_scenario(df)
    for p in PROTOCOLS:
        tops = r[p]["shap_tops"]
        base.setdefault(p, tops)
        rows.append(dict(removed_pct=int(frac * 100), protocol=p, rows=len(df),
                         mean_accuracy=round(r[p]["acc"], 2), pair_shap_top=tops,
                         pair_shap_pct=r[p]["shap_pcts"],
                         pairs_changed=sum(x != y for x, y in zip(tops, base[p]))))
    print(frac, len(df), {row["protocol"]: row["pairs_changed"] for row in rows[-2:]}, flush=True)

Path("reproduction/results").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv("reproduction/results/checklist_item1_sample_size_levels.csv", index=False)
