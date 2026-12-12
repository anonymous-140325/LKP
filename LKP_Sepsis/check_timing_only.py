"""Timing-leak control for the random-negative design.

Trains XGBoost on ONE feature -- target_hour, the hour into the ICU stay at
which each stay was snapshotted -- with no clinical values at all, using the
same patient-grouped 5-fold split as model_all8_cv.py.

If this scores well above chance (0.5), part of any model's score on this
design can come from *when* the snapshot was taken rather than from physiology.
Septic stays are snapshotted at onset (median ~2h into the stay); random
non-septic reference hours fall much later, so the two classes differ in
snapshot time.

Run: python check_timing_only.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

d = pd.read_parquet("per_stay_snapshot_base28_random_lags28.parquet").reset_index(drop=True)
y = d["is_sepsis"].astype(int)

print("Median snapshot hour (hours into ICU stay):")
print(d.groupby("is_sepsis")["target_hour"].median().rename({False: "non-septic", True: "septic"}).to_string())

aurocs, auprcs = [], []
for tr, te in GroupKFold(n_splits=5).split(d, y, groups=d["subject_id"]):
    ytr = y.iloc[tr]
    m = XGBClassifier(n_estimators=100, max_depth=4, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                      random_state=42, n_jobs=-1, eval_metric="logloss")
    m.fit(d.iloc[tr][["target_hour"]], ytr)
    p = m.predict_proba(d.iloc[te][["target_hour"]])[:, 1]
    aurocs.append(roc_auc_score(y.iloc[te], p))
    auprcs.append(average_precision_score(y.iloc[te], p))

print(f"\nsnapshot-hour-only, 5-fold: AUROC {np.mean(aurocs)*100:.1f} +/- {np.std(aurocs)*100:.1f}   "
      f"AUPRC {np.mean(auprcs)*100:.1f} +/- {np.std(auprcs)*100:.1f}   (chance AUROC = 50.0)")
