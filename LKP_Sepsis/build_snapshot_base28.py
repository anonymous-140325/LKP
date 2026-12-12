"""28-base-variable snapshot, positives at onset, three options for negatives.

  python build_snapshot_base28.py random   -> negative hour uniform within its own stay
  python build_snapshot_base28.py middle   -> negative hour at the midpoint of its own stay
  python build_snapshot_base28.py last     -> negative hour at the LAST hour of its own stay
                                              (near discharge -- the original design, biased
                                              toward stability, kept here only for comparison)
  python build_snapshot_base28.py matched  -> negative hour drawn from the
                                              positives' onset-hour distribution
                                              (removes the early-vs-mid-stay timing confound)

Both hours are clipped into the stay's [first_hour, last_hour] range. Values are
forward filled within the stay (no backward fill, so no post-snapshot values). No lags, no other engineered features.
"""
import sys

import numpy as np
import pandas as pd

MODE = sys.argv[1]
SEED = 42
SOFA_VARS = [
    "bg_pao2fio2ratio", "complete_blood_count_platelet", "vitalsign_mbp",
    "gcs_gcs", "gcs_gcs_motor", "gcs_gcs_verbal", "gcs_gcs_eyes", "chemistry_creatinine",
]

hourly = pd.read_parquet("hourly_wide.parquet")
cohort = pd.read_csv("cohort.csv", parse_dates=["icu_intime", "icu_outtime", "sepsis_onset_time"]).set_index("stay_id")

all_value_cols = [c for c in hourly.columns if c not in ("subject_id", "stay_id", "is_sepsis", "hour", "hours_from_onset")]
value_cols = [c for c in all_value_cols if c not in SOFA_VARS]

hourly = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
hourly[all_value_cols] = hourly.groupby("stay_id")[all_value_cols].transform(lambda s: s.ffill())

info = pd.concat([hourly.groupby("stay_id")["hour"].min().rename("first_hour"),
                  hourly.groupby("stay_id")["hour"].max().rename("last_hour")], axis=1)
info["is_sepsis"] = cohort["is_sepsis"].reindex(info.index)
info["onset"] = ((cohort["sepsis_onset_time"] - cohort["icu_intime"]).dt.total_seconds() // 3600).reindex(info.index)

rng = np.random.default_rng(SEED)
neg = ~info["is_sepsis"]
target = info["onset"].copy()
if MODE == "random":
    target[neg] = rng.integers(info.loc[neg, "first_hour"].to_numpy(), info.loc[neg, "last_hour"].to_numpy() + 1)
elif MODE == "middle":
    target[neg] = ((info.loc[neg, "first_hour"] + info.loc[neg, "last_hour"]) // 2).to_numpy()
elif MODE == "last":
    target[neg] = info.loc[neg, "last_hour"].to_numpy()
elif MODE == "matched":
    pos_onsets = info.loc[info["is_sepsis"], "onset"].dropna().to_numpy()
    target[neg] = rng.choice(pos_onsets, size=int(neg.sum()), replace=True)
else:
    raise SystemExit("mode must be 'random', 'middle', 'last', or 'matched'")
target = np.minimum(np.maximum(target.to_numpy(), info["first_hour"].to_numpy()), info["last_hour"].to_numpy())

tdf = pd.DataFrame({"stay_id": info.index, "target_hour": target.astype("int64")}).sort_values("target_hour")
snap = pd.merge_asof(tdf, hourly.sort_values("hour")[["stay_id", "hour"] + value_cols],
                     left_on="target_hour", right_on="hour", by="stay_id", direction="backward")
snap["is_sepsis"] = snap["stay_id"].map(info["is_sepsis"])
snap["subject_id"] = snap["stay_id"].map(cohort["subject_id"])
snap = snap[["subject_id", "stay_id", "is_sepsis", "target_hour"] + value_cols].reset_index(drop=True)

print(f"[{MODE}] rows={len(snap)}  positives={int(snap.is_sepsis.sum())}  base variables={len(value_cols)}")
print(snap.groupby("is_sepsis")["target_hour"].describe()[["25%", "50%", "75%"]])
snap.to_parquet(f"per_stay_snapshot_base28_{MODE}.parquet", index=False)
