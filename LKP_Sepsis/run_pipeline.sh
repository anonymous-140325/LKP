#!/bin/bash
# Reproduce the sepsis detection results end to end. Run from this folder, with the
# Python environment from requirements.txt active.
#
# Needs the local Postgres database "mimiciv" (schemas mimiciv_hosp, mimiciv_icu,
# mimiciv_derived, with the mimic-code concepts built) -- see README.md.
# Steps 1-3 query the database; steps 4-6 are local file transforms.
set -euo pipefail

PY="${PYTHON:-python}"

echo "== 1/8 cohort + Sepsis-3 label  -> cohort.csv"
"$PY" build_cohort.py

echo "== 2/8 curated variables (long format)  -> features_long.parquet"
"$PY" build_features.py

echo "== 3/8 hourly table  -> hourly_wide.parquet (+ per_stay_wide.parquet, unused downstream)"
"$PY" build_windows.py

echo "== 4/8 snapshots: onset for septic, random hour for non-septic (forward fill only)  -> per_stay_snapshot_base28_random.parquet"
"$PY" build_snapshot_base28.py random

echo "== 5/8 1-6h lags  -> per_stay_snapshot_base28_random_richer.parquet"
"$PY" build_richer_features.py per_stay_snapshot_base28_random.parquet

echo "== 6/8 drop suspicion + SOFA-component columns  -> per_stay_snapshot_base28_random_lags28.parquet"
"$PY" make_lags28.py random

echo "== 7/8 8 models x 5 folds (teacher + student)  -> model_all8_cv_results.csv"
"$PY" model_all8_cv.py

echo "== 8/8 single-threaded training and evaluation times  -> timing_mean.csv, timing_per_fold.csv"
"$PY" time_students.py

echo "Done. Optional snapshot-hour control: $PY check_timing_only.py"
