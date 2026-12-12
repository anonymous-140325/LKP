"""Single-threaded timing of the eight students (for the performance table).

Reuses the model code in model_all8_cv.py without changing it.
Training time   = teacher fit + teacher predictions on train + student tree + K.
Evaluation time = seconds per test sample, measured two ways:
  eval_row  : build the patient dict from the table row, then classify
  eval_rule : classify_one only

Run from this folder:  python time_students.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import platform
import time

source = open("model_all8_cv.py", encoding="utf-8").read()
ns = {}
exec(source.split("gkf = GroupKFold(")[0], ns)  # definitions and data loading only

ns["torch"].set_num_threads(1)
_RF, _XGB = ns["RandomForestClassifier"], ns["XGBClassifier"]
ns["RandomForestClassifier"] = lambda **kw: _RF(**{**kw, "n_jobs": 1})
ns["XGBClassifier"] = lambda **kw: _XGB(**{**kw, "n_jobs": 1})

np, pd = ns["np"], ns["pd"]
d, y_all, groups, cols = ns["d"], ns["y_all"], ns["groups"], ns["candidate_cols"]
rows = []
print("platform:", platform.platform(), "|", platform.processor(), flush=True)


def build_K(Xtr_df, labels, FEATURES):
    tree = ns["DecisionTreeClassifier"](
        max_depth=ns["SURROGATE_DEPTH"], min_samples_leaf=ns["MIN_SAMPLES_LEAF"],
        criterion=ns["SURROGATE_CRITERION"], class_weight="balanced", random_state=ns["SEED"])
    tree.fit(Xtr_df, labels)
    return ns["tree_to_K"](tree, FEATURES)


def time_eval(K, Xte_df, yte, FEATURES):
    classify = ns["classify_one"]
    scores = []
    t0 = time.perf_counter()
    for _, row in Xte_df.iterrows():
        patient = {f: row[f] for f in FEATURES}
        pred, conf = classify(patient, K)
        scores.append(conf if pred == 1 else 1 - conf)
    eval_row = (time.perf_counter() - t0) / len(Xte_df)

    patients = Xte_df.to_dict("records")
    t0 = time.perf_counter()
    for patient in patients:
        classify(patient, K)
    eval_rule = (time.perf_counter() - t0) / len(patients)
    return eval_row, eval_rule, ns["roc_auc_score"](yte, scores)


splits = ns["GroupKFold"](n_splits=ns["N_FOLDS"]).split(d, y_all, groups=groups)
for fold, (tr_idx, te_idx) in enumerate(splits, 1):
    train, test = d.iloc[tr_idx], d.iloc[te_idx]
    ytr, yte = y_all.iloc[tr_idx], y_all.iloc[te_idx]
    miss = train[cols].isna().mean()
    FEATURES = [c for c in cols if miss[c] <= ns["MISSINGNESS_DROP_THRESHOLD"]]
    med = train[FEATURES].median()
    Xtr_df, Xte_df = train[FEATURES].fillna(med), test[FEATURES].fillna(med)

    for name in ns["ALL_MODELS"]:
        t0 = time.perf_counter()
        Xtr_std, Xte_std = ns["standardize"](Xtr_df, Xte_df)
        if name == "autoencoder_latent":
            pw = (ytr == 0).sum() / max(1, (ytr == 1).sum())
            best = None
            for dim in ns["AE_EMBEDDING_DIMS_TO_COMPARE"]:
                ae = ns["train_autoencoder"](Xtr_std, ytr.to_numpy(), dim, pw)
                z_train, _ = ns["autoencoder_embed"](ae, Xtr_std)
                z_test, _ = ns["autoencoder_embed"](ae, Xte_std)
                depth = ns["select_surrogate_depth"](pd.DataFrame(z_train), ytr)
                clf = ns["DecisionTreeClassifier"](
                    max_depth=depth, min_samples_leaf=ns["MIN_SAMPLES_LEAF"],
                    class_weight="balanced", random_state=ns["SEED"]).fit(z_train, ytr)
                bacc = ns["balanced_accuracy_score"](yte, clf.predict(z_test))
                if best is None or bacc > best[0]:
                    best = (bacc, clf, z_train)
            labels = best[1].predict(best[2])
        else:
            teacher, uses_std, _ = ns["fit_flat_teacher"](name, Xtr_df, Xtr_std, ytr)
            labels = teacher.predict(Xtr_std if uses_std else Xtr_df)
        K = build_K(Xtr_df, labels, FEATURES)
        training = time.perf_counter() - t0

        eval_row, eval_rule, auroc = time_eval(K, Xte_df, yte, FEATURES)
        rows.append(dict(fold=fold, model=name, training_s=training, eval_row_s=eval_row,
                         eval_rule_s=eval_rule, rules=len(K), auroc=auroc))
        print(f"fold {fold} {name:<20} train {training:8.1f}s  eval_row {eval_row:.2e}s  "
              f"eval_rule {eval_rule:.2e}s  rules {len(K):4d}  AUROC {auroc:.3f}", flush=True)
        pd.DataFrame(rows).to_csv("timing_per_fold.csv", index=False)

mean = pd.DataFrame(rows).drop(columns="fold").groupby("model", sort=False).mean()
mean.to_csv("timing_mean.csv")
print("\nMEAN OVER FOLDS")
print(mean.to_string(float_format=lambda v: f"{v:.4g}"))
