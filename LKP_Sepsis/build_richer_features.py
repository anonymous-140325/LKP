"""
Add richer features to a snapshot table:

  {var}_hours_since_obs  -- hours between the snapshot time and the last
                            time this variable was actually observed
  {var}_ever_observed    -- was this variable observed at all, up to and
                            including the snapshot time (0/1)
  {var}_lag{1..6}h       -- last known value of this variable as of
                            (snapshot_hour - lag), i.e. a short trend
                            window leading up to the snapshot

Uses the raw (un-filled) values in hourly_wide, so that ever_observed and
hours_since_obs reflect the real observation pattern. make_lags28.py drops
those two flag families before modelling.

Usage: python build_richer_features.py <snapshot_file.parquet> [lag1 lag2 ...]
Default lags: 1 2 3 4 5 6 (hours).
"""
import sys

import pandas as pd

IN_PATH = sys.argv[1] if len(sys.argv) > 1 else "per_stay_snapshot_lead6.parquet"
LAGS = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else [1, 2, 3, 4, 5, 6]
OUT_PATH = IN_PATH.replace(".parquet", "_richer.parquet")

snapshot = pd.read_parquet(IN_PATH)
raw_hourly = pd.read_parquet("hourly_wide.parquet")

value_cols = [c for c in raw_hourly.columns if c not in ("subject_id", "stay_id", "is_sepsis", "hour", "hours_from_onset")]
raw_hourly = raw_hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)

# per-variable ffill-only lastval / lastobshour / everobs, computed on the
# genuine (sparse, un-filled) observation pattern
aug_cols = {}
for f in value_cols:
    aug_cols[f"{f}__lastval"] = raw_hourly.groupby("stay_id")[f].ffill()
    obs_hour = raw_hourly["hour"].where(raw_hourly[f].notna())
    aug_cols[f"{f}__lastobshour"] = obs_hour.groupby(raw_hourly["stay_id"]).ffill()
    aug_cols[f"{f}__everobs"] = raw_hourly[f].notna().astype(float).groupby(raw_hourly["stay_id"]).cummax()

augmented = pd.concat(
    [raw_hourly[["stay_id", "hour"]], pd.DataFrame(aug_cols, index=raw_hourly.index)], axis=1
).sort_values("hour")

lookup_cols = list(aug_cols.keys())


def asof_lookup(target_hours: pd.Series) -> pd.DataFrame:
    """nearest hour <= target_hours, per stay, returning the aug_cols."""
    lookup = pd.DataFrame({"stay_id": snapshot["stay_id"], "__target": target_hours}).sort_values("__target")
    return pd.merge_asof(
        lookup, augmented, left_on="__target", right_on="hour",
        by="stay_id", direction="backward",
    ).sort_index()


print("Computing hours_since_obs / ever_observed at snapshot time...")
at_snapshot = asof_lookup(snapshot["target_hour"])
result_cols = {}
for f in value_cols:
    result_cols[f"{f}_hours_since_obs"] = snapshot["target_hour"].to_numpy() - at_snapshot[f"{f}__lastobshour"].to_numpy()
    result_cols[f"{f}_ever_observed"] = at_snapshot[f"{f}__everobs"].fillna(0.0).to_numpy()

for lag in LAGS:
    print(f"Computing lag{lag}h features...")
    at_lag = asof_lookup(snapshot["target_hour"] - lag)
    for f in value_cols:
        result_cols[f"{f}_lag{lag}h"] = at_lag[f"{f}__lastval"].to_numpy()

richer = pd.concat([snapshot, pd.DataFrame(result_cols, index=snapshot.index)], axis=1)
print(f"\n{IN_PATH}: {snapshot.shape[1]} cols -> {richer.shape[1]} cols "
      f"({len(value_cols)} vars x (1 base + 1 hours_since + 1 ever_obs + {len(LAGS)} lags) = "
      f"{len(value_cols) * (3 + len(LAGS))} engineered + {snapshot.shape[1]} original)")

richer.to_parquet(OUT_PATH, index=False)
print(f"Saved to {OUT_PATH}")
