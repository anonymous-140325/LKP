"""
Eight teacher architectures, each distilled into a decision-tree student, with
5-fold patient-grouped cross-validation. Reports mean +/- std of teacher and
student accuracy, AUROC and AUPRC per model.

Run: python model_all8_cv.py
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                              roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from xgboost import XGBClassifier

SEED = 42
N_FOLDS = 5
AE_EMBEDDING_DIMS_TO_COMPARE = (16, 10)
AE_EPOCHS = 60
AE_BATCH_SIZE = 256
AE_LR = 1e-3
MISSINGNESS_DROP_THRESHOLD = 0.5
MIN_SAMPLES_LEAF = 100
SURROGATE_DEPTH = 15
SURROGATE_CRITERION = "entropy"
MAX_ITER_LINEAR = 2000
C_REGULARIZATION = 1.0
EQUAL_PRIORS = (0.5, 0.5)
DEPTHS_TO_SEARCH = range(2, 7)
FLAT_MODELS = ["tree", "logreg", "svm_linear", "lda", "gnb", "random_forest", "xgboost"]
ALL_MODELS = FLAT_MODELS + ["autoencoder_latent"]

IN_PATH = "per_stay_snapshot_base28_random_lags28.parquet"
d = pd.read_parquet(IN_PATH).reset_index(drop=True)
candidate_cols = [c for c in d.columns if c not in ("subject_id", "stay_id", "is_sepsis", "target_hour")]
y_all = d["is_sepsis"].astype(int)
groups = d["subject_id"]
print(f"Loaded {IN_PATH}: {len(d)} rows")


def standardize(Xtr, Xte):
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0).replace(0, 1.0)
    return ((Xtr - mean) / std).to_numpy(float), ((Xte - mean) / std).to_numpy(float)


def select_surrogate_depth(X, y, depths=DEPTHS_TO_SEARCH):
    scores = {}
    for depth in depths:
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_SAMPLES_LEAF,
                                     class_weight="balanced", random_state=SEED)
        scores[depth] = cross_val_score(clf, X, y, cv=5, scoring="balanced_accuracy").mean()
    return max(scores, key=lambda dd: (scores[dd], dd))


def fit_flat_teacher(name, Xtr_df, Xtr_std, ytr):
    if name == "tree":
        depth = select_surrogate_depth(Xtr_df, ytr)
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_SAMPLES_LEAF,
                                   class_weight="balanced", random_state=SEED)
        t.fit(Xtr_df, ytr)
        return t, False, None
    if name == "logreg":
        t = LogisticRegression(C=C_REGULARIZATION, max_iter=MAX_ITER_LINEAR, class_weight="balanced", random_state=SEED)
        t.fit(Xtr_std, ytr)
        return t, True, "proba"
    if name == "svm_linear":
        t = LinearSVC(C=C_REGULARIZATION, max_iter=5000, class_weight="balanced", dual="auto", random_state=SEED)
        t.fit(Xtr_std, ytr)
        return t, True, "decision"
    if name == "lda":
        t = LinearDiscriminantAnalysis(priors=EQUAL_PRIORS)
        t.fit(Xtr_std, ytr)
        return t, True, "proba"
    if name == "gnb":
        t = GaussianNB(priors=EQUAL_PRIORS)
        t.fit(Xtr_std, ytr)
        return t, True, "proba"
    if name == "random_forest":
        t = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=MIN_SAMPLES_LEAF,
                                   class_weight="balanced", random_state=SEED, n_jobs=-1)
        t.fit(Xtr_df, ytr)
        return t, False, "proba"
    if name == "xgboost":
        pw = (ytr == 0).sum() / max(1, (ytr == 1).sum())
        t = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, scale_pos_weight=pw,
                          random_state=SEED, n_jobs=-1, eval_metric="logloss")
        t.fit(Xtr_df, ytr)
        return t, False, "proba"
    raise ValueError(name)


def teacher_score(model, X, kind):
    return model.decision_function(X) if kind == "decision" else model.predict_proba(X)[:, 1]


def evaluate(y_true, y_pred, y_score):
    return dict(accuracy=accuracy_score(y_true, y_pred), auroc=roc_auc_score(y_true, y_score),
               auprc=average_precision_score(y_true, y_score))


def tree_to_K(tree, feature_names):
    tree_, class_names, K = tree.tree_, tree.classes_, []
    def recurse(node, conditions):
        if tree_.feature[node] != -2:
            f, thr = feature_names[tree_.feature[node]], float(tree_.threshold[node])
            recurse(tree_.children_left[node], conditions + [{"feature": f, "op": "<=", "threshold": thr}])
            recurse(tree_.children_right[node], conditions + [{"feature": f, "op": ">", "threshold": thr}])
            return
        v = tree_.value[node][0]
        pred = int(class_names[int(v.argmax())])
        K.append({"conditions": conditions, "confidence": float(v.max()),
                  "support": int(tree_.n_node_samples[node]), "predicted_label": pred})
    recurse(0, [])
    return K


def satisfies(p, c):
    v, op, r = p[c["feature"]], c["op"], c["threshold"]
    return v <= r if op == "<=" else v > r


def violation(p, c):
    v, op, r = p[c["feature"]], c["op"], c["threshold"]
    return max(0.0, v - r) if op == "<=" else max(0.0, r - v)


def classify_one(p, K):
    m = [r for r in K if all(satisfies(p, c) for c in r["conditions"])]
    if len(m) == 1:
        return m[0]["predicted_label"], m[0]["confidence"]
    if len(m) > 1:
        r = max(m, key=lambda r: r["confidence"] * r["support"])
        return r["predicted_label"], r["confidence"]
    r = min(K, key=lambda r: sum(violation(p, c) for c in r["conditions"]))
    return r["predicted_label"], r["confidence"]


def distill_and_eval(Xtr_df, Xtr_in, ytr_pred_source, Xte_df, FEATURES):
    surrogate = DecisionTreeClassifier(max_depth=SURROGATE_DEPTH, min_samples_leaf=MIN_SAMPLES_LEAF,
                                       criterion=SURROGATE_CRITERION, class_weight="balanced", random_state=SEED)
    surrogate.fit(Xtr_df, ytr_pred_source)
    K = tree_to_K(surrogate, FEATURES)
    preds, scores = [], []
    for _, row in Xte_df.iterrows():
        patient = {f: row[f] for f in FEATURES}
        pred, conf = classify_one(patient, K)
        preds.append(pred)
        scores.append(conf if pred == 1 else 1 - conf)
    return np.array(preds), np.array(scores), surrogate.get_n_leaves()


class SupervisedAutoencoder(nn.Module):
    def __init__(self, n_features, embedding_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, embedding_dim), nn.ReLU())
        self.decoder = nn.Linear(embedding_dim, n_features)
        self.classifier_head = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), self.classifier_head(z), z


def train_autoencoder(X, y, embedding_dim, pos_weight):
    torch.manual_seed(SEED)
    model = SupervisedAutoencoder(X.shape[1], embedding_dim)
    opt = torch.optim.Adam(model.parameters(), lr=AE_LR)
    recon_fn, clf_fn = nn.MSELoss(), nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), batch_size=AE_BATCH_SIZE, shuffle=True)
    model.train()
    for _ in range(AE_EPOCHS):
        for xb, yb in loader:
            opt.zero_grad()
            x_hat, logit, _ = model(xb)
            (recon_fn(x_hat, xb) + clf_fn(logit, yb)).backward()
            opt.step()
    return model


def autoencoder_embed(model, X):
    model.eval()
    with torch.no_grad():
        _, logit, z = model(torch.tensor(X, dtype=torch.float32))
        return z.numpy(), torch.sigmoid(logit).squeeze(1).numpy()


gkf = GroupKFold(n_splits=N_FOLDS)
fold_splits = list(gkf.split(d, y_all, groups=groups))

all_results = {m: {"teacher": [], "student": []} for m in ALL_MODELS}

for fold, (tr_idx, te_idx) in enumerate(fold_splits, 1):
    t_start = time.time()
    print(f"\n{'#'*70}\nFOLD {fold}/{N_FOLDS}\n{'#'*70}")
    train, test = d.iloc[tr_idx], d.iloc[te_idx]
    ytr, yte = y_all.iloc[tr_idx], y_all.iloc[te_idx]

    miss = train[candidate_cols].isna().mean()
    FEATURES = [c for c in candidate_cols if miss[c] <= MISSINGNESS_DROP_THRESHOLD]
    med = train[FEATURES].median()
    Xtr_df, Xte_df = train[FEATURES].fillna(med), test[FEATURES].fillna(med)
    Xtr_std, Xte_std = standardize(Xtr_df, Xte_df)
    print(f"  features kept: {len(FEATURES)}")

    for name in FLAT_MODELS:
        teacher, uses_std, score_kind = fit_flat_teacher(name, Xtr_df, Xtr_std, ytr)
        Xtr_in, Xte_in = (Xtr_std, Xte_std) if uses_std else (Xtr_df, Xte_df)
        t_pred = teacher.predict(Xte_in)
        t_score = teacher_score(teacher, Xte_in, score_kind) if score_kind else teacher.predict_proba(Xte_in)[:, 1]
        t_metrics = evaluate(yte, t_pred, t_score)
        all_results[name]["teacher"].append(t_metrics)

        teacher_train_labels = teacher.predict(Xtr_in)
        s_pred, s_score, n_rules = distill_and_eval(Xtr_df, Xtr_in, teacher_train_labels, Xte_df, FEATURES)
        s_metrics = evaluate(yte, s_pred, s_score)
        all_results[name]["student"].append(s_metrics)
        print(f"  {name:<14} teacher AUROC={t_metrics['auroc']:.3f}  student AUROC={s_metrics['auroc']:.3f} ({n_rules} rules)")

    # autoencoder_latent
    pos_weight = (ytr == 0).sum() / max(1, (ytr == 1).sum())
    best = None
    for dim in AE_EMBEDDING_DIMS_TO_COMPARE:
        ae = train_autoencoder(Xtr_std, ytr.to_numpy(), dim, pos_weight)
        z_train, _ = autoencoder_embed(ae, Xtr_std)
        z_test, _ = autoencoder_embed(ae, Xte_std)
        depth = select_surrogate_depth(pd.DataFrame(z_train), ytr)
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_SAMPLES_LEAF,
                                     class_weight="balanced", random_state=SEED)
        clf.fit(z_train, ytr)
        bacc = balanced_accuracy_score(yte, clf.predict(z_test))
        if best is None or bacc > best["bacc"]:
            best = dict(dim=dim, clf=clf, z_train=z_train, z_test=z_test, bacc=bacc)
    clf = best["clf"]
    t_pred, t_score = clf.predict(best["z_test"]), clf.predict_proba(best["z_test"])[:, 1]
    t_metrics = evaluate(yte, t_pred, t_score)
    all_results["autoencoder_latent"]["teacher"].append(t_metrics)

    teacher_train_labels = clf.predict(best["z_train"])
    s_pred, s_score, n_rules = distill_and_eval(Xtr_df, None, teacher_train_labels, Xte_df, FEATURES)
    s_metrics = evaluate(yte, s_pred, s_score)
    all_results["autoencoder_latent"]["student"].append(s_metrics)
    print(f"  {'autoencoder_latent':<14} teacher AUROC={t_metrics['auroc']:.3f}  student AUROC={s_metrics['auroc']:.3f} ({n_rules} rules, dim={best['dim']})")
    print(f"  fold {fold} done in {time.time()-t_start:.0f}s")


def fmt(vals):
    arr = np.array(vals) * 100
    return f"{arr.mean():.1f} +/- {arr.std():.1f}"


print("\n" + "=" * 100)
print(f"{'model':<20}{'':<10}{'accuracy':>16}{'AUROC':>16}{'AUPRC':>16}")
summary_rows = []
for name in ALL_MODELS:
    for role in ["teacher", "student"]:
        rs = all_results[name][role]
        accs, aurocs, auprcs = [r["accuracy"] for r in rs], [r["auroc"] for r in rs], [r["auprc"] for r in rs]
        print(f"{name:<20}{role:<10}{fmt(accs):>16}{fmt(aurocs):>16}{fmt(auprcs):>16}")
        summary_rows.append(dict(model=name, role=role, accuracy=fmt(accs), auroc=fmt(aurocs), auprc=fmt(auprcs)))

pd.DataFrame(summary_rows).to_csv("model_all8_cv_results.csv", index=False)
print("\nSaved model_all8_cv_results.csv")
