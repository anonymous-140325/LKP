"""Build the sepsis-positive / sepsis-negative ICU stay cohort.

Inclusion criteria (legitimate eligibility filters, not severity-based):
  - adult patients (admission_age >= 18)
  - at least 6 hours in the ICU, so there's enough time-series data to window

Label:
  - is_sepsis = True  -> stay_id appears in mimiciv_derived.sepsis3
  - is_sepsis = False -> stay_id does not appear there
"""
import pandas as pd

from db import get_engine

engine = get_engine()

query = """
SELECT
    d.subject_id,
    d.hadm_id,
    d.stay_id,
    d.gender,
    d.admission_age,
    d.icu_intime,
    d.icu_outtime,
    d.los_icu,
    d.hospital_expire_flag,
    d.first_icu_stay,
    (s.stay_id IS NOT NULL) AS is_sepsis,
    s.sofa_time AS sepsis_onset_time,
    s.sofa_score
FROM mimiciv_derived.icustay_detail d
LEFT JOIN mimiciv_derived.sepsis3 s
    ON d.stay_id = s.stay_id
WHERE d.admission_age >= 18
  AND d.los_icu >= 0.25
"""

cohort = pd.read_sql(query, engine)

print(f"Total eligible stays: {len(cohort)}")
print(cohort["is_sepsis"].value_counts())

cohort.to_csv("cohort.csv", index=False)
print("Saved to cohort.csv")
