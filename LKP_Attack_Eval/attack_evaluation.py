#!/usr/bin/env python3
"""Security attack evaluation for the blow-acoustic LKP implementation.

Attacks:
  1. Pairwise authentication-decision extraction (surrogate model).
  2. Semantic-concept inversion (16 concepts -> original 43 acoustic features).
  3. Known-member semantic-similarity membership inference (sample-level).

The target model is retrained on a per-user member split. This is necessary
because LKP_Blow_Acoustic/train.py trains on every file, leaving no genuine non-member
samples for membership inference. Latent normalization statistics are fitted on
member samples only, then applied unchanged to member and non-member samples.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter

# This folder holds only the attack code. The LKP pipeline modules (dataset
# loader, feature extraction, models, matcher, rule engine) and the dataset
# live in ../LKP_Blow_Acoustic and are imported from there, so the pipeline is
# not duplicated. Do not write .pyc files into that folder.
HERE = Path(__file__).resolve().parent
BLOW_DIR = HERE.parent / "LKP_Blow_Acoustic"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BLOW_DIR))

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score, matthews_corrcoef,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from dataset_loader import load_dataset
from feature_extraction import extract_features
from model_factory import create_model
from variational_autoencoder import VariationalAutoencoder
from knowledge_matcher import match_profile
from rule_engine import evaluate_rules

SEED = 42
INPUT_DIM = 43
LATENT_DIM = 16
DEFAULT_MODEL_TYPE = "AUTOENCODER"
DEFAULT_EPOCHS = 200
LR = 0.001
LAMBDA_T = 2.0
MARGIN = 1.0
VAE_KL_WEIGHT = 0.001
GLOBAL_THRESHOLD = 0.98
KNN_K = 3
KNN_BOUNDARY_STD_MULTIPLIER = 0.05
CONCEPT_NAMES = [
    "BlowStrength", "BlowDuration", "RhythmStability",
    "SpectralConsistency", "NoiseLevel",
] + [f"Latent_{i:02d}" for i in range(5, 16)]
FEATURE_NAMES = [f"feature_{i:02d}" for i in range(INPUT_DIM)]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class HardTripletLoss(nn.Module):
    """Same hard-positive/hard-negative loss used in LKP_Blow_Acoustic/train.py."""
    def __init__(self, margin: float = MARGIN):
        super().__init__()
        self.margin = margin

    def forward(self, latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        losses = []
        for i in range(latent.shape[0]):
            dists = ((latent - latent[i]) ** 2).sum(dim=1)
            pos_mask = labels == labels[i]
            pos_mask[i] = False
            neg_mask = labels != labels[i]
            if not torch.any(pos_mask) or not torch.any(neg_mask):
                continue
            d_pos = dists[pos_mask].max()
            d_neg = dists[neg_mask].min()
            losses.append(torch.clamp(d_pos - d_neg + self.margin, min=0.0))
        if not losses:
            return latent.new_tensor(0.0)
        return torch.stack(losses).mean()


def split_per_user(paths, labels, train_fraction: float, seed: int):
    """Stratified within each identity; preserve at least two member samples/user."""
    rng = np.random.default_rng(seed)
    by_user: dict[str, list[int]] = {}
    for i, user in enumerate(labels):
        by_user.setdefault(user, []).append(i)
    member_idx, nonmember_idx = [], []
    for user, indices in sorted(by_user.items()):
        if len(indices) < 4:
            raise ValueError(
                f"User {user!r} has only {len(indices)} recordings. At least 4 per user "
                "are required for this protocol (2+ teacher-training samples, a "
                "known-member reference, and held-out non-members)."
            )
        indices = np.asarray(indices, dtype=int)
        rng.shuffle(indices)
        n_train = int(round(len(indices) * train_fraction))
        n_train = max(2, min(n_train, len(indices) - 1))
        member_idx.extend(indices[:n_train].tolist())
        nonmember_idx.extend(indices[n_train:].tolist())
    return np.asarray(sorted(member_idx)), np.asarray(sorted(nonmember_idx))


def train_target_model(X_train: np.ndarray, y_train: list[str], model_type: str,
                       epochs: int, checkpoint: Path) -> torch.nn.Module:
    """Train with LKP_Blow_Acoustic/train.py architecture/loss/hyperparameters."""
    users = sorted(set(y_train))
    user_to_idx = {u: i for i, u in enumerate(users)}
    labels = torch.tensor([user_to_idx[u] for u in y_train], dtype=torch.long)
    x = torch.tensor(X_train, dtype=torch.float32)
    model = create_model(model_type, input_dim=INPUT_DIM, latent_dim=LATENT_DIM)
    criterion = nn.MSELoss()
    triplet = HardTripletLoss(MARGIN)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    model.train()
    start = perf_counter()
    for epoch in range(epochs):
        optimizer.zero_grad()
        if isinstance(model, VariationalAutoencoder):
            recon, latent, logvar = model(x)
            loss_kl = -0.5 * torch.mean(1 + logvar - latent.pow(2) - logvar.exp())
        else:
            latent = model.encode(x)
            recon = model.decode(latent)
            loss_kl = x.new_tensor(0.0)
        loss_recon = criterion(recon, x)
        loss_triplet = triplet(latent, labels)
        loss = loss_recon + LAMBDA_T * loss_triplet + VAE_KL_WEIGHT * loss_kl
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(f"[TRAIN] epoch={epoch+1}/{epochs} total={loss.item():.6f} "
                  f"recon={loss_recon.item():.6f} triplet={loss_triplet.item():.6f}")
    model.eval()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    print(f"[TRAIN] checkpoint saved: {checkpoint} ({perf_counter()-start:.1f}s)")
    return model


def encode_all(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        latent = model.encode(torch.tensor(X, dtype=torch.float32)).cpu().numpy()
    return np.asarray(latent, dtype=np.float32)


def concepts_from_latents(latents: np.ndarray, member_indices: np.ndarray):
    """Exact concept_mapper.py z-score + sigmoid; statistics use members only."""
    mu = latents[member_indices].mean(axis=0)
    sd = latents[member_indices].std(axis=0) + 1e-8
    z = (latents - mu) / sd
    z = np.clip(z, -60.0, 60.0)
    values = 1.0 / (1.0 + np.exp(-z))
    return values.astype(np.float32), mu, sd


def profile_dict(user: str, concepts: np.ndarray, path: str):
    return {
        "user_id": user,
        "sample_path": path,
        "concepts": {name: float(value) for name, value in zip(CONCEPT_NAMES, concepts)},
    }


def confidence_for_pair(probe: dict, reference: dict) -> float:
    similarity, scores = match_profile(
        probe["concepts"], reference["concepts"], verbose=False
    )
    return float(evaluate_rules(scores, similarity, verbose=False))


def build_lkp_user_models(member_profiles: list[dict]):
    """Reproduce main.py's per-user genuine-score KNN acceptance boundaries."""
    grouped: dict[str, list[dict]] = {}
    for p in member_profiles:
        grouped.setdefault(p["user_id"], []).append(p)
    models = {}
    for user, samples in grouped.items():
        genuine = []
        for i, a in enumerate(samples):
            for j, b in enumerate(samples):
                if i != j:
                    genuine.append(confidence_for_pair(a, b))
        if len(genuine) < KNN_K + 1:
            models[user] = {"knn": None, "max_distance": None, "fallback": True}
            continue
        arr = np.asarray(genuine).reshape(-1, 1)
        knn = NearestNeighbors(n_neighbors=KNN_K).fit(arr)
        d, _ = knn.kneighbors(arr)
        mean_d = d.mean(axis=1)
        boundary = float(mean_d.mean() + KNN_BOUNDARY_STD_MULTIPLIER * mean_d.std())
        models[user] = {"knn": knn, "max_distance": boundary, "fallback": False}
    return models


def lkp_accept(confidence: float, claimed_user: str, user_models: dict) -> bool:
    state = user_models.get(claimed_user)
    if state is None or state["fallback"]:
        return confidence >= GLOBAL_THRESHOLD
    d, _ = state["knn"].kneighbors(np.asarray([[confidence]], dtype=float))
    return float(d.mean()) <= state["max_distance"]


def run_extraction(profiles: list[dict], member_profiles: list[dict], out: Path,
                   seed: int):
    """Extract LKP's pairwise accept/reject function from concept-pair queries."""
    user_models = build_lkp_user_models(member_profiles)
    rows, groups = [], []
    # The enrolled reference gallery is the member set. The attacker sees the
    # probe and reference concept vectors and receives the LKP accept/reject bit.
    for probe_i, probe in enumerate(profiles):
        pvec = np.asarray([probe["concepts"][k] for k in CONCEPT_NAMES], dtype=np.float32)
        for ref in member_profiles:
            if probe["sample_path"] == ref["sample_path"]:
                continue
            rvec = np.asarray([ref["concepts"][k] for k in CONCEPT_NAMES], dtype=np.float32)
            conf = confidence_for_pair(probe, ref)
            accepted = int(lkp_accept(conf, ref["user_id"], user_models))
            rows.append(np.concatenate([pvec, rvec]))
            groups.append((probe_i, accepted, probe["sample_path"], ref["user_id"]))
    Xpair = np.vstack(rows)
    y = np.asarray([g[1] for g in groups], dtype=int)
    group_ids = np.asarray([g[0] for g in groups])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, test_idx = next(splitter.split(Xpair, y, groups=group_ids))
    if len(np.unique(y[test_idx])) < 2:
        raise ValueError("Extraction test pairs contain only one decision class; "
                         "increase the number/diversity of recordings.")
    results = []
    budgets = [0.10, 0.25, 0.50, 1.00]
    rng = np.random.default_rng(seed)
    for fraction in budgets:
        n_query = max(20, int(round(len(train_idx) * fraction)))
        n_query = min(n_query, len(train_idx))
        selected = rng.choice(train_idx, size=n_query, replace=False)
        clf = RandomForestClassifier(
            n_estimators=400, class_weight="balanced", min_samples_leaf=1,
            random_state=seed, n_jobs=-1
        )
        clf.fit(Xpair[selected], y[selected])
        pred = clf.predict(Xpair[test_idx])
        # prob = clf.predict_proba(Xpair[test_idx])[:, 1]  # only needed for AUC
        result = {
            "query_budget_fraction": fraction,
            "query_budget_pairs": int(n_query),
            "test_pairs": int(len(test_idx)),
            # "decision_fidelity": float(accuracy_score(y[test_idx], pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred)),
            "precision_accept": float(precision_score(y[test_idx], pred, zero_division=0)),
            "recall_accept": float(recall_score(y[test_idx], pred, zero_division=0)),
            "f1_accept": float(f1_score(y[test_idx], pred, zero_division=0)),
            # Not reported in the paper's model extraction table:
            # "specificity_reject": float(recall_score(y[test_idx], pred, pos_label=0, zero_division=0)),
            # "mcc": float(matthews_corrcoef(y[test_idx], pred)),
            # "auc": float(roc_auc_score(y[test_idx], prob)),
            # "tn": int(confusion_matrix(y[test_idx], pred, labels=[0,1]).ravel()[0]),
            # "fp": int(confusion_matrix(y[test_idx], pred, labels=[0,1]).ravel()[1]),
            # "fn": int(confusion_matrix(y[test_idx], pred, labels=[0,1]).ravel()[2]),
            # "tp": int(confusion_matrix(y[test_idx], pred, labels=[0,1]).ravel()[3]),
        }
        results.append(result)
    pd.DataFrame({
        "probe_sample": [groups[i][2] for i in test_idx],
        "claimed_reference_user": [groups[i][3] for i in test_idx],
        "lkp_accept": y[test_idx],
    }).to_csv(out / "extraction_test_queries.csv", index=False)
    pd.DataFrame(results).to_csv(out / "extraction_query_budget_results.csv", index=False)
    pd.DataFrame(results).to_csv(out / "model_extraction_metrics.csv", index=False)
    return {
        "description": "Random Forest surrogate trained on concatenated probe/reference semantic concepts only; target is the actual LKP accept/reject decision under the per-user KNN rule of LKP_Blow_Acoustic/main.py.",
        "attacker_input_dimensions": 32,
        "attacker_input": "16 probe concepts + 16 reference concepts; target confidence is not exposed to the surrogate",
        "split": "probe-sample-grouped; no probe recording appears in both surrogate train and test queries",
        "results_by_query_budget": results,
    }


def run_inversion(X: np.ndarray, concepts: np.ndarray, member_idx: np.ndarray,
                  nonmember_idx: np.ndarray, out: Path, seed: int):
    """Train a concept-to-43-feature decoder on member auxiliary pairs; test on nonmembers."""
    if len(member_idx) < 10 or len(nonmember_idx) < 2:
        return {"status": "not_run", "reason": "Insufficient member/non-member examples."}
    aux_idx, _ = train_test_split(member_idx, test_size=0.25, random_state=seed)
    x_scaler = StandardScaler().fit(concepts[aux_idx])
    y_scaler = StandardScaler().fit(X[aux_idx])
    Xa = x_scaler.transform(concepts[aux_idx])
    Ya = y_scaler.transform(X[aux_idx])
    Xt = x_scaler.transform(concepts[nonmember_idx])
    model = RandomForestRegressor(
        n_estimators=500, min_samples_leaf=1, max_features=1.0,
        random_state=seed, n_jobs=-1
    )
    model.fit(Xa, Ya)
    pred_scaled = model.predict(Xt)
    pred = y_scaler.inverse_transform(pred_scaled)
    truth = X[nonmember_idx]
    # Standardized errors prevent high-magnitude MFCC coefficients dominating.
    truth_z = y_scaler.transform(truth)
    pred_z = y_scaler.transform(pred)
    denom = np.linalg.norm(truth, axis=1) * np.linalg.norm(pred, axis=1)
    cosine = np.divide((truth * pred).sum(axis=1), denom,
                       out=np.zeros_like(denom), where=denom > 1e-12)
    pd.DataFrame(pred, columns=[f"reconstructed_{i:02d}" for i in range(INPUT_DIM)]).to_csv(
        out / "inversion_reconstructed_features.csv", index=False)
    pd.DataFrame(truth, columns=[f"original_{i:02d}" for i in range(INPUT_DIM)]).to_csv(
        out / "inversion_ground_truth_features.csv", index=False)
    per_feature = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "mae": np.mean(np.abs(truth - pred), axis=0),
        "rmse": np.sqrt(np.mean((truth - pred) ** 2, axis=0)),
        "standardized_rmse": np.sqrt(np.mean((truth_z - pred_z) ** 2, axis=0)),
    })
    per_feature.to_csv(out / "inversion_per_feature_metrics.csv", index=False)
    inversion_result = {
        "description": "Multi-output Random Forest decoder. Attacker input is the 16 semantic concepts; original 43-D features are regression targets only. Assumes paired auxiliary concept-feature examples from member recordings.",
        "auxiliary_member_examples": int(len(aux_idx)),
        "held_out_nonmember_test_examples": int(len(nonmember_idx)),
        "raw_feature_mse": float(mean_squared_error(truth, pred)),
        "raw_feature_rmse": float(np.sqrt(mean_squared_error(truth, pred))),
        "raw_feature_mae": float(mean_absolute_error(truth, pred)),
        "standardized_feature_rmse": float(np.sqrt(mean_squared_error(truth_z, pred_z))),
        "mean_row_cosine_similarity": float(np.mean(cosine)),
        "r2_uniform_average": float(r2_score(truth, pred, multioutput="uniform_average")),
    }
    pd.DataFrame([inversion_result]).to_csv(out / "model_inversion_metrics.csv", index=False)
    return inversion_result


def run_membership(concepts: np.ndarray, member_idx: np.ndarray,
                   nonmember_idx: np.ndarray, out: Path, seed: int):
    """Known-member concept-neighbour attack for sample-level training membership."""
    rng = np.random.default_rng(seed)
    # A subset of actual member concept profiles is assumed known to the attacker.
    gallery_n = max(1, int(round(0.40 * len(member_idx))))
    gallery_idx = rng.choice(member_idx, size=gallery_n, replace=False)
    hidden_members = np.setdiff1d(member_idx, gallery_idx)
    candidate_idx = np.concatenate([hidden_members, nonmember_idx])
    labels = np.concatenate([np.ones(len(hidden_members), dtype=int),
                             np.zeros(len(nonmember_idx), dtype=int)])
    if len(hidden_members) < 2 or len(nonmember_idx) < 2:
        return {"status": "not_run", "reason": "Insufficient hidden members/non-members."}

    # Split candidate set into attacker calibration and final evaluation.
    cal_idx, test_idx = train_test_split(
        np.arange(len(candidate_idx)), test_size=0.60,
        random_state=seed, stratify=labels
    )
    scaler = StandardScaler().fit(concepts[gallery_idx])
    gallery = scaler.transform(concepts[gallery_idx])
    candidate_z = scaler.transform(concepts[candidate_idx])
    nn_model = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(gallery)
    distances, _ = nn_model.kneighbors(candidate_z)
    # Larger score means more likely to be a member.
    scores = -distances[:, 0]
    fpr_cal, tpr_cal, thresholds = roc_curve(labels[cal_idx], scores[cal_idx])
    best = int(np.argmax(tpr_cal - fpr_cal))
    threshold = float(thresholds[best])
    y_pred = (scores[test_idx] >= threshold).astype(int)
    y_test = labels[test_idx]
    auc = float(roc_auc_score(y_test, scores[test_idx]))
    fpr, tpr, _ = roc_curve(y_test, scores[test_idx])
    eligible = np.where(fpr <= 0.01)[0]
    pd.DataFrame({
        "sample_index": candidate_idx[test_idx],
        "is_member": y_test,
        "nearest_known_member_distance": -scores[test_idx],
        "membership_score": scores[test_idx],
        "predicted_member": y_pred,
    }).to_csv(out / "membership_test_predictions.csv", index=False)
    result = {
        "status": "completed",
        "attack": "known-member semantic-concept nearest-neighbour inference",
        "attacker_input": "16 semantic concept values only",
        "assumption": "Attacker knows a subset of genuine member concept profiles and has a labelled calibration set for threshold selection.",
        "membership_definition": "sample-level membership in the autoencoder's teacher-training set",
        "known_member_gallery_size": int(gallery_n),
        "calibration_candidates": int(len(cal_idx)),
        "test_candidates": int(len(test_idx)),
        "threshold_selected_on_calibration": threshold,
        "attack_accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "precision_member": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall_member_tpr": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_member": float(f1_score(y_test, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "auc": auc,
        "tpr_at_fpr_le_1pct": float(np.max(tpr[eligible])) if len(eligible) else 0.0,
        "tn": int(confusion_matrix(y_test, y_pred, labels=[0,1]).ravel()[0]),
        "fp": int(confusion_matrix(y_test, y_pred, labels=[0,1]).ravel()[1]),
        "fn": int(confusion_matrix(y_test, y_pred, labels=[0,1]).ravel()[2]),
        "tp": int(confusion_matrix(y_test, y_pred, labels=[0,1]).ravel()[3]),
    }
    pd.DataFrame([result]).to_csv(out / "model_membership_inference_metrics.csv", index=False)
    return result


def write_paper_report(result: dict, out: Path) -> None:
    """Write paper-oriented metric tables from measured results only."""
    attacks = result["attacks"]
    lines = ["# LKP blow-acoustic attack-evaluation report", "",
             "Generated from measured values in `attack_results.json`; no missing values are imputed.", "",
             "## 1. Model extraction", "",
             "The surrogate is compared with the LKP oracle's binary accept/reject decisions.", "",
             # "| Query budget | Queried pairs | Test pairs | Fidelity | Balanced accuracy | Precision | Recall | F1 | Specificity | AUC | MCC |",
             # "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
             "| Query budget | Queried pairs | Test pairs | Balanced accuracy | Precision | Recall | F1 |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    ex = attacks["model_extraction"]
    for r in ex.get("results_by_query_budget", []):
        # lines.append(f"| {r['query_budget_fraction']:.0%} | {r['query_budget_pairs']} | {r['test_pairs']} | {r['decision_fidelity']:.4f} | {r['balanced_accuracy']:.4f} | {r['precision_accept']:.4f} | {r['recall_accept']:.4f} | {r['f1_accept']:.4f} | {r['specificity_reject']:.4f} | {r['auc']:.4f} | {r['mcc']:.4f} |")
        lines.append(f"| {r['query_budget_fraction']:.0%} | {r['query_budget_pairs']} | {r['test_pairs']} | {r['balanced_accuracy']:.4f} | {r['precision_accept']:.4f} | {r['recall_accept']:.4f} | {r['f1_accept']:.4f} |")
    if not ex.get("results_by_query_budget"):
        lines.append(f"Not completed: {ex.get('reason', ex.get('status', 'no result'))}.")

    inv = attacks["model_inversion"]
    lines += ["", "## 2. Model inversion", "",
              "Lower MSE, RMSE, MAE, and standardized RMSE indicate lower reconstruction error. Higher cosine similarity and R² indicate better reconstruction.", ""]
    if inv.get("status") == "not_run":
        lines.append(f"Not completed: {inv.get('reason', 'insufficient data')}.")
    else:
        lines += ["| Auxiliary member examples | Non-member test examples | MSE | RMSE | MAE | Standardized RMSE | Cosine similarity | R² |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        lines.append(f"| {inv['auxiliary_member_examples']} | {inv['held_out_nonmember_test_examples']} | {inv['raw_feature_mse']:.6f} | {inv['raw_feature_rmse']:.6f} | {inv['raw_feature_mae']:.6f} | {inv['standardized_feature_rmse']:.6f} | {inv['mean_row_cosine_similarity']:.4f} | {inv['r2_uniform_average']:.4f} |")

    mem = attacks["membership_inference"]
    lines += ["", "## 3. Membership inference", "",
              "Positive class is member. TPR at FPR ≤ 1% is measured on the held-out test set and is unstable when the test set is small.", ""]
    if mem.get("status") == "not_run":
        lines.append(f"Not completed: {mem.get('reason', 'insufficient data')}.")
    else:
        lines += ["| Gallery size | Calibration candidates | Test candidates | Accuracy | Balanced accuracy | Precision | TPR/Recall | F1 | AUC | TPR at FPR ≤ 1% | MCC |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        lines.append(f"| {mem['known_member_gallery_size']} | {mem['calibration_candidates']} | {mem['test_candidates']} | {mem['attack_accuracy']:.4f} | {mem['balanced_accuracy']:.4f} | {mem['precision_member']:.4f} | {mem['recall_member_tpr']:.4f} | {mem['f1_member']:.4f} | {mem['auc']:.4f} | {mem['tpr_at_fpr_le_1pct']:.4f} | {mem['mcc']:.4f} |")
    lines += ["", "## Interpretation cautions", "",
              # "- Extraction fidelity measures reproduction of the tested decision interface, not recovery of target parameters.",
              "- Extraction scores measure reproduction of the tested decision interface, not recovery of target parameters.",
              "- Inversion measures reconstruction of the 43-D feature vector, not reconstruction of the original waveform.",
              "- Membership inference is a known-member-gallery baseline, not a shadow-model attack; its assumptions include access to known member concept profiles and labelled calibration candidates.", ""]
    (out / "attack_results_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(BLOW_DIR / "dataset"),
                        help="Dataset root (default: ../LKP_Blow_Acoustic/dataset).")
    parser.add_argument("--out", default=str(HERE / "attack_results"))
    parser.add_argument("--model-type", default=DEFAULT_MODEL_TYPE,
                        choices=["AUTOENCODER", "VAE", "TRANSFORMER_AUTOENCODER"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--train-fraction", type=float, default=0.70,
                        help="Per-user fraction used to train the target autoencoder.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not 0.50 <= args.train_fraction < 1.0:
        parser.error("--train-fraction must be in [0.50, 1.0).")
    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths, labels = load_dataset(args.dataset)
    if len(paths) == 0:
        raise RuntimeError(f"No audio files found under {args.dataset!r}.")
    print(f"[DATA] recordings={len(paths)} users={len(set(labels))}")
    member_idx, nonmember_idx = split_per_user(paths, labels, args.train_fraction, args.seed)
    print(f"[SPLIT] teacher members={len(member_idx)} non-members={len(nonmember_idx)}")

    # Exact 43-D feature extraction used by the LKP_Blow_Acoustic project.
    X = np.vstack([extract_features(p) for p in paths]).astype(np.float32)
    if X.shape[1] != INPUT_DIM:
        raise ValueError(f"Expected {INPUT_DIM} features from feature_extraction.py, got {X.shape[1]}.")
    model = train_target_model(X[member_idx], [labels[i] for i in member_idx],
                               args.model_type, args.epochs, out / "target_model.pth")
    latents = encode_all(model, X)
    concepts, latent_mean, latent_std = concepts_from_latents(latents, member_idx)

    # Export exact concept values for reproducibility and independent analysis.
    rows = []
    member_set = set(member_idx.tolist())
    for i, (path, user) in enumerate(zip(paths, labels)):
        row = {"sample_index": i, "sample_path": path, "user_id": user,
               "is_member": int(i in member_set)}
        row.update({name: float(v) for name, v in zip(CONCEPT_NAMES, concepts[i])})
        row.update({name: float(v) for name, v in zip(FEATURE_NAMES, X[i])})
        rows.append(row)
    concept_df = pd.DataFrame(rows)
    concept_df.to_csv(out / "semantic_concepts_and_ground_truth.csv", index=False)
    np.savez(out / "concept_normalization.npz", latent_mean=latent_mean, latent_std=latent_std)

    profiles = [profile_dict(user, concepts[i], path)
                for i, (path, user) in enumerate(zip(paths, labels))]
    member_profiles = [profiles[i] for i in member_idx]

    print("\n[ATTACK 1/3] Pairwise model extraction")
    extraction_result = run_extraction(profiles, member_profiles, out, args.seed)
    print("\n[ATTACK 2/3] Semantic-concept model inversion")
    inversion_result = run_inversion(X, concepts, member_idx, nonmember_idx, out, args.seed)
    print("\n[ATTACK 3/3] Semantic-concept membership inference")
    membership_result = run_membership(concepts, member_idx, nonmember_idx, out, args.seed)

    result = {
        "project_pipeline": {
            "feature_dimension": INPUT_DIM,
            "latent_dimension": LATENT_DIM,
            "concept_names": CONCEPT_NAMES,
            "concept_mapping": "z=(latent-latent_mean)/(latent_std+1e-8); concept=sigmoid(z)",
            "normalization_statistics": "fitted on teacher-training members only",
            "model_type": args.model_type,
            "epochs": args.epochs,
            "teacher_training_samples": int(len(member_idx)),
            "held_out_nonmember_samples": int(len(nonmember_idx)),
        },
        "attacks": {
            "model_extraction": extraction_result,
            "model_inversion": inversion_result,
            "membership_inference": membership_result,
        },
    }
    (out / "attack_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_paper_report(result, out)
    print("\n========== ATTACK SUMMARY ==========")
    print(json.dumps(result, indent=2))
    print(f"\n[COMPLETE] Results: {out.resolve()}")

if __name__ == "__main__":
    main()
