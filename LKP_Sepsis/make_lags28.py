"""Final feature-assembly step before modeling.

Takes the *_richer.parquet written by build_richer_features.py, removes the
two families of columns that must not reach the models, and writes the file
that model_all8_cv.py reads.

  1. ever_observed / hours_since_obs columns -- encode "was this test already
     ordered", i.e. clinician suspicion rather than physiology.
  2. Every column derived from the 8 variables that are direct inputs to the
     SOFA score (and therefore to the sepsis3 label): PaO2/FiO2, platelets,
     MAP, GCS (+3 components), creatinine -- base values AND their lags.

Result: 28 base variables + 28 x 6 lag columns = 196 candidate features
(+ subject_id, stay_id, is_sepsis, target_hour).

Run: python make_lags28.py random
"""
import sys

import pandas as pd

DESIGN = sys.argv[1] if len(sys.argv) > 1 else "random"

SOFA_VARS = [
    "bg_pao2fio2ratio", "complete_blood_count_platelet", "vitalsign_mbp",
    "gcs_gcs", "gcs_gcs_motor", "gcs_gcs_verbal", "gcs_gcs_eyes",
    "chemistry_creatinine",
]

src = f"per_stay_snapshot_base28_{DESIGN}_richer.parquet"
dst = f"per_stay_snapshot_base28_{DESIGN}_lags28.parquet"

df = pd.read_parquet(src)

suspicion = [c for c in df.columns if c.endswith("_ever_observed") or c.endswith("_hours_since_obs")]
df = df.drop(columns=suspicion)

sofa_cols = [c for c in df.columns if any(c == v or c.startswith(v + "_") for v in SOFA_VARS)]
df = df.drop(columns=sofa_cols)

print(f"{src}: dropped {len(suspicion)} suspicion cols + {len(sofa_cols)} SOFA-component cols")
print(f"-> {dst}: {df.shape[1]} columns ({df.shape[1] - 4} features + 4 id/label cols)")
df.to_parquet(dst, index=False)
