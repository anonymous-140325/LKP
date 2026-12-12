"""Pull all curated vitals/labs for the cohort into one long-format table.

Source concept tables (already cleaned/pivoted by mimic-code):
  - vitalsign, gcs           -> keyed by stay_id (ICU-specific)
  - chemistry, coagulation,
    complete_blood_count, bg -> keyed by hadm_id (hospital-admission-wide,
                                 so we filter charttime to inside the ICU
                                 stay window to attribute readings correctly)

Output: features_long.parquet, columns:
  subject_id, hadm_id, stay_id, is_sepsis, charttime, variable, value
"""
import pandas as pd

from db import get_engine

engine = get_engine()

cohort = pd.read_csv("cohort.csv", parse_dates=["icu_intime", "icu_outtime", "sepsis_onset_time"])
cohort_cols = cohort[["subject_id", "hadm_id", "stay_id", "is_sepsis", "icu_intime", "icu_outtime"]]

STAY_KEYED = {
    "vitalsign": ["heart_rate", "sbp", "dbp", "mbp", "resp_rate", "temperature", "spo2", "glucose"],
    "gcs": ["gcs", "gcs_motor", "gcs_verbal", "gcs_eyes"],
}

HADM_KEYED = {
    "chemistry": ["aniongap", "bicarbonate", "bun", "calcium", "chloride", "creatinine", "glucose", "sodium", "potassium"],
    "coagulation": ["inr", "pt", "ptt"],
    "complete_blood_count": ["hematocrit", "hemoglobin", "platelet", "wbc"],
    "bg": ["po2", "pco2", "pao2fio2ratio", "ph", "baseexcess", "bicarbonate", "lactate", "glucose"],
}

long_frames = []

for table, value_cols in STAY_KEYED.items():
    cols = ", ".join(["stay_id", "charttime"] + value_cols)
    df = pd.read_sql(f"SELECT {cols} FROM mimiciv_derived.{table}", engine, parse_dates=["charttime"])
    df = df.merge(cohort_cols, on="stay_id", how="inner")
    long = df.melt(
        id_vars=["subject_id", "hadm_id", "stay_id", "is_sepsis", "charttime"],
        value_vars=value_cols,
        var_name="variable",
        value_name="value",
    ).dropna(subset=["value"])
    long["variable"] = table + "_" + long["variable"]
    long_frames.append(long)
    print(f"{table}: {len(df)} rows pulled -> {len(long)} long rows")

for table, value_cols in HADM_KEYED.items():
    cols = ", ".join(["hadm_id", "charttime"] + value_cols)
    df = pd.read_sql(f"SELECT {cols} FROM mimiciv_derived.{table}", engine, parse_dates=["charttime"])
    df = df.merge(cohort_cols, on="hadm_id", how="inner")
    df = df[(df["charttime"] >= df["icu_intime"]) & (df["charttime"] <= df["icu_outtime"])]
    long = df.melt(
        id_vars=["subject_id", "hadm_id", "stay_id", "is_sepsis", "charttime"],
        value_vars=value_cols,
        var_name="variable",
        value_name="value",
    ).dropna(subset=["value"])
    long["variable"] = table + "_" + long["variable"]
    long_frames.append(long)
    print(f"{table}: {len(df)} rows pulled -> {len(long)} long rows")

features = pd.concat(long_frames, ignore_index=True)
features = features.drop_duplicates()
print(f"\nTotal long-format rows: {len(features)}")

features.to_parquet("features_long.parquet", index=False)
print("Saved to features_long.parquet")
