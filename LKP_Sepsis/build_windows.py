"""Turn the long-format features into two ML-ready shapes:

1. hourly_wide.parquet   - one row per (stay_id, ICU-relative hour), one
                            column per variable (mean within that hour).
                            Includes hours_from_onset (relative to
                            sepsis_onset_time; NaN for non-sepsis stays) so
                            you can align/window around onset later.

2. per_stay_wide.parquet - one row per stay, mean/min/max/std/count of each
                            variable across the whole stay. For quick
                            baselines that don't need the time axis.
"""
import pandas as pd

cohort = pd.read_csv("cohort.csv", parse_dates=["icu_intime", "icu_outtime", "sepsis_onset_time"])
features = pd.read_parquet("features_long.parquet")

meta = cohort[["stay_id", "icu_intime", "sepsis_onset_time"]].copy()
meta["onset_hour"] = ((meta["sepsis_onset_time"] - meta["icu_intime"]).dt.total_seconds() // 3600)

features = features.merge(meta, on="stay_id", how="left")
features["hour"] = ((features["charttime"] - features["icu_intime"]).dt.total_seconds() // 3600).astype(int)

# ---------- 1. Hourly wide ----------
hourly = (
    features.pivot_table(
        index=["subject_id", "stay_id", "is_sepsis", "hour"],
        columns="variable",
        values="value",
        aggfunc="mean",
    )
    .reset_index()
)
onset_lookup = meta.set_index("stay_id")["onset_hour"]
hourly["hours_from_onset"] = hourly["hour"] - hourly["stay_id"].map(onset_lookup)

hourly.to_parquet("hourly_wide.parquet", index=False)
print(f"hourly_wide: {hourly.shape[0]} rows x {hourly.shape[1]} cols -> hourly_wide.parquet")

# ---------- 2. Per-stay wide ----------
grouped = features.groupby(["subject_id", "stay_id", "is_sepsis", "variable"])["value"]
stats = grouped.agg(["mean", "min", "max", "std", "count"]).reset_index()
per_stay = stats.pivot_table(
    index=["subject_id", "stay_id", "is_sepsis"],
    columns="variable",
    values=["mean", "min", "max", "std", "count"],
)
per_stay.columns = [f"{var}_{stat}" for stat, var in per_stay.columns]
per_stay = per_stay.reset_index()

per_stay.to_parquet("per_stay_wide.parquet", index=False)
print(f"per_stay_wide: {per_stay.shape[0]} rows x {per_stay.shape[1]} cols -> per_stay_wide.parquet")
