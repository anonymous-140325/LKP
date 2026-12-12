"""Export one fold's sepsis student (K) and its test inputs for the ZKP prototype.

Reuses the code in ../../LKP_Sepsis/model_all8_cv.py without changing it. Run build steps 1-6 of
../../LKP_Sepsis/run_pipeline.sh first, so the modelling parquet exists there.

Outputs (in OUTDIR, default: this folder)
  K.json                  rules and feature order (no patient rows)
  private/test_inputs.csv preprocessed MIMIC-IV test rows + Python decision.
                          Patient-level data under the PhysioNet DUA: keep local.

Run:  python export_k.py [student] [fold] [outdir]     (default: xgboost 1 .)
student: tree, logreg, svm_linear, lda, gnb, random_forest, xgboost, autoencoder_latent
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = sys.argv[1] if len(sys.argv) > 1 else "xgboost"
FOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 1
OUT = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else HERE

SEPSIS = HERE.parent.parent / "LKP_Sepsis"
os.chdir(SEPSIS)  # model_all8_cv.py reads its data by relative path
source = open("model_all8_cv.py", encoding="utf-8").read()
ns = {}
exec(source.split("gkf = GroupKFold(")[0], ns)  # definitions and data loading only
assert STUDENT in ns["ALL_MODELS"], f"student must be one of {ns['ALL_MODELS']}"
np, pd = ns["np"], ns["pd"]

d, y_all, groups, cols = ns["d"], ns["y_all"], ns["groups"], ns["candidate_cols"]
tr_idx, te_idx = list(ns["GroupKFold"](n_splits=ns["N_FOLDS"]).split(d, y_all, groups=groups))[FOLD - 1]
train, test = d.iloc[tr_idx], d.iloc[te_idx]
ytr, yte = y_all.iloc[tr_idx], y_all.iloc[te_idx]

miss = train[cols].isna().mean()
FEATURES = [c for c in cols if miss[c] <= ns["MISSINGNESS_DROP_THRESHOLD"]]
med = train[FEATURES].median()
Xtr_df, Xte_df = train[FEATURES].fillna(med), test[FEATURES].fillna(med)
Xtr_std, Xte_std = ns["standardize"](Xtr_df, Xte_df)

if STUDENT == "autoencoder_latent":
    # same procedure as model_all8_cv.py (embedding size chosen on the test fold there too)
    pw = (ytr == 0).sum() / max(1, (ytr == 1).sum())
    best = None
    for dim in ns["AE_EMBEDDING_DIMS_TO_COMPARE"]:
        ae = ns["train_autoencoder"](Xtr_std, ytr.to_numpy(), dim, pw)
        z_train, _ = ns["autoencoder_embed"](ae, Xtr_std)
        z_test, _ = ns["autoencoder_embed"](ae, Xte_std)
        depth = ns["select_surrogate_depth"](pd.DataFrame(z_train), ytr)
        clf = ns["DecisionTreeClassifier"](max_depth=depth, min_samples_leaf=ns["MIN_SAMPLES_LEAF"],
                                           class_weight="balanced", random_state=ns["SEED"]).fit(z_train, ytr)
        bacc = ns["balanced_accuracy_score"](yte, clf.predict(z_test))
        if best is None or bacc > best[0]:
            best = (bacc, clf, z_train)
    labels = best[1].predict(best[2])
else:
    teacher, uses_std, _ = ns["fit_flat_teacher"](STUDENT, Xtr_df, Xtr_std, ytr)
    labels = teacher.predict(Xtr_std if uses_std else Xtr_df)

tree = ns["DecisionTreeClassifier"](
    max_depth=ns["SURROGATE_DEPTH"], min_samples_leaf=ns["MIN_SAMPLES_LEAF"],
    criterion=ns["SURROGATE_CRITERION"], class_weight="balanced", random_state=ns["SEED"])
tree.fit(Xtr_df, labels)
K = ns["tree_to_K"](tree, FEATURES)

preds, scores = [], []
for patient in Xte_df.to_dict("records"):
    pred, conf = ns["classify_one"](patient, K)
    preds.append(pred)
    scores.append(conf if pred == 1 else 1 - conf)

metrics = ns["evaluate"](yte, preds, scores)
print(f"{STUDENT} fold {FOLD}: {len(K)} rules, {len(FEATURES)} features, {len(preds)} test stays")
print("  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "K.json", "w", encoding="utf-8") as f:
    json.dump({"student": STUDENT, "fold": FOLD, "features": FEATURES, "rules": K}, f)

(OUT / "private").mkdir(exist_ok=True)
out = Xte_df.copy()
out["python_pred"] = preds
out.to_csv(OUT / "private" / "test_inputs.csv", index=False, float_format="%.17g")
print(f"wrote {OUT / 'K.json'} and private/test_inputs.csv")
