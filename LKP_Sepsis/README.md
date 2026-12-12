# LKP for sepsis detection on MIMIC-IV

Code and results for the sepsis detection use case: eight teacher architectures, each distilled into a
student that classifies with a rule set `K` alone. MIMIC-IV, 5-fold patient-grouped cross-validation.

The zero-knowledge proof of the student's inference is in [`../ZKP_Implementation`](../ZKP_Implementation).

## Results

Student model (rule set `K` distilled from each teacher), mean ± std over 5 folds, in %:

| Teacher architecture | Accuracy | AUROC | AUPRC |
|---|---|---|---|
| **XGBoost** | **83.0 ± 0.4** | **88.0 ± 0.3** | **83.7 ± 0.5** |
| Autoencoder | 79.1 ± 1.2 | 84.1 ± 1.0 | 80.0 ± 2.0 |
| Random Forest | 81.0 ± 0.4 | 83.3 ± 0.4 | 75.6 ± 0.5 |
| Decision Tree | 81.4 ± 0.6 | 81.8 ± 0.7 | 73.2 ± 1.6 |
| Gaussian Naive Bayes | 75.9 ± 0.8 | 81.4 ± 0.3 | 75.6 ± 0.3 |
| Logistic Regression | 73.1 ± 1.2 | 79.3 ± 1.4 | 76.2 ± 2.0 |
| SVM (linear) | 72.5 ± 1.4 | 78.7 ± 1.7 | 75.5 ± 2.3 |
| LDA | 71.5 ± 1.6 | 77.3 ± 1.7 | 73.5 ± 2.1 |

Teacher models, same folds:

| Teacher | Accuracy | AUROC | AUPRC |
|---|---|---|---|
| XGBoost | 84.9 ± 0.4 | 91.3 ± 0.2 | 89.8 ± 0.3 |
| Random Forest | 81.8 ± 0.5 | 89.3 ± 0.2 | 87.5 ± 0.4 |
| Decision Tree | 81.5 ± 0.7 | 86.7 ± 0.5 | 81.8 ± 0.8 |
| Autoencoder | 76.3 ± 0.5 | 82.2 ± 0.6 | 77.4 ± 1.0 |
| Gaussian Naive Bayes | 76.1 ± 0.9 | 81.4 ± 0.4 | 80.2 ± 0.5 |
| Logistic Regression | 72.5 ± 1.0 | 77.3 ± 1.3 | 76.5 ± 1.3 |
| SVM (linear) | 72.1 ± 0.9 | 76.9 ± 1.2 | 75.9 ± 1.3 |
| LDA | 71.1 ± 0.9 | 75.9 ± 1.2 | 74.5 ± 1.3 |

Raw numbers: `results/model_all8_cv_results.csv`. Full run log: `results/model_all8_cv.log`.

Training and evaluation time of each student, single-threaded, mean over 5 folds
(`results/timing_mean.csv`, per fold in `results/timing_per_fold.csv`):

| Student | Rules (mean) | Training (s) | Evaluation (s per stay) |
|---|---|---|---|
| XGBoost | 322 | 5.6 | 3.60e-4 |
| Random Forest | 107 | 20.1 | 2.00e-4 |
| LDA | 490 | 2.0 | 4.67e-4 |
| Autoencoder | 440 | 103.3 | 4.34e-4 |
| Logistic Regression | 485 | 2.1 | 4.66e-4 |
| SVM (linear) | 486 | 32.2 | 4.70e-4 |
| Decision Tree | 61 | 12.9 | 1.66e-4 |
| Gaussian Naive Bayes | 259 | 1.7 | 3.10e-4 |

Training covers fitting the teacher, its predictions on the training fold, the student tree and `K`.
Evaluation covers building the stay's record and classifying it with `K`.

## What was evaluated

- **Data:** MIMIC-IV v3.1 (`hosp` + `icu`), loaded into a local PostgreSQL database with the
  `mimic-code` concept tables built (`mimiciv_derived`).
- **Cohort:** adult ICU stays (age >= 18, ICU stay >= 6 h): 93,360 stays modelled, 41,248 septic (44.2%).
- **Label:** Sepsis-3 (SOFA >= 2 with suspected infection) from `mimiciv_derived.sepsis3`, unmodified.
  The label is per ICU stay; its onset time is `sofa_time`. It is assigned retrospectively, because the
  antibiotic and culture records that establish suspected infection can follow the onset hour.
- **Task:** detection at onset, not advance prediction. MIMIC-IV has no clinician-diagnosis timestamp,
  so the horizon is zero hours.
- **Snapshot (one row per stay):** septic stays at their Sepsis-3 onset hour; non-septic stays at an
  hour drawn uniformly at random within their own ICU stay (seed 42). Hours are counted from ICU admission.
- **Features:** 28 directly measured variables (7 vitals, 8 chemistry, 3 CBC, 3 coagulation, 7 blood gas),
  value at the snapshot hour plus 1-6 h lags = 196 candidates. Values are forward-filled within the stay
  (no backward fill, so nothing measured after the snapshot hour is used). Excluded: the 8 variables that
  are direct SOFA inputs (PaO2/FiO2, platelets, MAP, GCS and its 3 components, creatinine) and their lags,
  and the "ever measured" / "hours since measured" flags (they encode clinician suspicion).
- **Split / validation:** 5-fold `GroupKFold` on `subject_id` (a patient's stays never straddle
  train and test). Per fold, computed on the training part only: the missingness filter (columns with
  more than 50% missing are dropped; 79-81 of 196 columns survive), median imputation, and standardization.
  The surviving columns come from 21 variables: all seven blood gas variables, including lactate, exceed
  the missingness threshold.
- **Models:** decision tree, logistic regression, linear SVM, LDA, Gaussian NB, random forest, XGBoost,
  supervised autoencoder + tree. Hyperparameters are in `model_all8_cv.py`.
- **Student:** a decision tree (depth <= 15, entropy, min 100 samples per leaf) is fit on the
  teacher's own predictions on the training fold and converted to an if/then rule set `K`
  (about 50-110 rules for the decision tree and random forest, up to about 490 for the linear models,
  depending on the teacher and fold). The student classifies test patients using `K` alone; exactly one rule
  matches any complete input.

## Files

| File | Role |
|---|---|
| `db.py` | SQLAlchemy engine to the local `mimiciv` database |
| `build_cohort.py` | cohort + Sepsis-3 label + onset time -> `cohort.csv` |
| `build_features.py` | curated variables from the `mimiciv_derived` tables -> `features_long.parquet` |
| `build_windows.py` | hourly table -> `hourly_wide.parquet` |
| `build_snapshot_base28.py` | one snapshot per stay (`random` mode used here), forward fill only |
| `build_richer_features.py` | 1-6 h lags (also writes the flag columns that are dropped next) |
| `make_lags28.py` | drops flag and SOFA-component columns -> modelling file |
| `model_all8_cv.py` | 8 models x 5 folds, teacher + student -> results |
| `time_students.py` | single-threaded training and evaluation times of the 8 students |
| `check_timing_only.py` | snapshot-hour control (see caveats) |
| `run_pipeline.sh` | runs everything in order |
| `results/` | results CSV, run logs, timing tables |

## Reproducing

Prerequisites (not included):

1. Credentialed PhysioNet access to MIMIC-IV v3.1 loaded into PostgreSQL 17 as database `mimiciv`
   (schemas `mimiciv_hosp`, `mimiciv_icu`, `mimiciv_derived`), with the
   [mimic-code](https://github.com/MIT-LCP/mimic-code) concepts built. Connection details are in `db.py`
   (user `postgres`, localhost:5432, password via `pgpass.conf`).
2. Python 3.11 and `pip install -r requirements.txt`.

```bash
bash run_pipeline.sh          # the model step took about 4 minutes per fold on a 16-thread laptop CPU
python check_timing_only.py   # optional
```

Everything is seeded (42) and `GroupKFold` is deterministic. The autoencoder is trained with a fixed torch
seed, but its results can differ slightly across machines and library versions.

## Caveats to keep with these numbers

- **Timing confound in the random-hour design.** Septic stays are snapshotted at a median of 2 h into
  the ICU stay, non-septic ones at a median of 16 h. A model given only the snapshot hour (no clinical
  values) reaches **AUROC 84.6 ± 0.3 and AUPRC 78.7 ± 0.5** (`check_timing_only.py`; chance AUROC = 50;
  output in `results/check_timing_only.log`), so part of the scores above can come from when the
  snapshot was taken rather than from physiology. They should not be read as performance in continuous
  bedside monitoring.
- **± is the std across 5 folds**, not a confidence interval. Folds share most of their training data,
  so it understates true uncertainty.
- **Autoencoder row:** the embedding size (16 vs 10) is chosen by balanced accuracy on the held-out
  test fold of each split. That is selection on test data (two candidates only), so that row is slightly
  optimistic. The other seven rows tune nothing on test data.
- **Students can beat their teachers** (logistic regression, SVM, LDA, autoencoder). The student is a
  deep tree fit to the teacher's labels, so it is a different, more flexible model than a linear teacher.
- **Single dataset, single site, no external validation.** Sepsis-3 labels are derived from the same
  chart data the features come from.
- **Timing machine:** the times above were measured on a laptop with an 11th Gen Intel Core i7-11800H
  (8 cores, 16 threads) and 64 GB of RAM running Windows 11, with every library limited to one thread.

## Data use

The intermediate files (`cohort.csv`, `*.parquet`) contain patient-level MIMIC-IV records (`subject_id`,
`stay_id`). MIMIC-IV is distributed under a credentialed data use agreement that does not permit
redistribution, so they are excluded by `.gitignore` and must not be shared. Recipients regenerate the
data from their own PhysioNet access.
