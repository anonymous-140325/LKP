# LKP attack evaluation (blow-acoustic)

Model extraction, model inversion and membership inference against the blow-acoustic LKP models. This folder
holds only the attack code. The pipeline modules and the dataset are imported from the sibling folder
`../LKP_Blow_Acoustic`.

```text
LKP_Blow_Acoustic/    dataset/, feature extraction, models, matcher, rule engine
LKP_Attack_Eval/      attack_evaluation.py, requirements.txt, this README
```

## 1. Install

Python 3.13 and the versions in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The versions matter. The model extraction scores change noticeably with other library versions (for example,
scikit-learn 1.9.1 gives different surrogate results from 1.7.0).

## 2. Run

From this folder. The default target model is the autoencoder, used in the main attack evaluation:

```bash
python attack_evaluation.py
```

The variational autoencoder and the transformer autoencoder, reported in the appendix:

```bash
python attack_evaluation.py --model-type VAE --out attack_results_vae
python attack_evaluation.py --model-type TRANSFORMER_AUTOENCODER --out attack_results_transformer
```

Each run trains its own target model (200 epochs, seed 42) on the CPU and takes a few minutes, so no
pre-trained checkpoint is needed. Other options: `--dataset`, `--out`, `--epochs`, `--train-fraction`, `--seed`.

## 3. Reference results

Obtained with the defaults and the versions in `requirements.txt` on a CPU (Windows 11). The split is per user:
350 member and 150 non-member recordings.

**Model extraction** (52,397 test pairs; query budgets of 12,225 / 30,563 / 61,126 / 122,253 pairs). Precision,
recall and F1 refer to the accept class.

| Target model | Query budget | Bal. Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Autoencoder | 10% | 58.60% | 64.49% | 17.99% | 28.13% |
| | 25% | 61.43% | 65.38% | 23.86% | 34.96% |
| | 50% | 63.93% | 66.67% | 29.01% | 40.43% |
| | 100% | 66.54% | 68.23% | 34.34% | 45.69% |
| VAE | 10% | 52.67% | 45.02% | 5.89% | 10.41% |
| | 25% | 53.11% | 52.90% | 6.67% | 11.85% |
| | 50% | 54.52% | 50.56% | 9.77% | 16.37% |
| | 100% | 56.50% | 55.37% | 13.84% | 22.14% |
| Transformer autoencoder | 10% | 53.92% | 49.86% | 8.56% | 14.61% |
| | 25% | 56.90% | 58.19% | 14.69% | 23.45% |
| | 50% | 59.28% | 60.26% | 19.66% | 29.64% |
| | 100% | 62.98% | 63.79% | 27.26% | 38.19% |

The autoencoder extraction table in the paper comes from an earlier run. It differs from the values above by
about 0.2 points at the 100% budget and by up to about 3 points at the smaller budgets.

**Model inversion** (262 auxiliary member examples, 150 held-out non-member recordings).

| Metric | Autoencoder | VAE | Transformer autoencoder |
|---|---|---|---|
| MSE | 154.6305 | 251.9178 | 154.0357 |
| RMSE | 12.4350 | 15.8719 | 12.4111 |
| MAE | 3.9456 | 4.4809 | 4.5644 |
| Standardized RMSE | 0.7268 | 0.7330 | 0.8165 |
| Uniform-average R-squared | 0.4541 | 0.4422 | 0.3090 |

**Membership inference** (gallery 140, calibration 144, test 216).

| Metric | Autoencoder | VAE | Transformer autoencoder |
|---|---|---|---|
| Accuracy | 41.20% | 47.22% | 43.52% |
| Balanced accuracy | 47.70% | 52.06% | 50.63% |
| Precision (member) | 47.83% | 63.04% | 62.50% |
| Recall / TPR (member) | 8.73% | 23.02% | 7.94% |
| F1 (member) | 14.77% | 33.72% | 14.08% |
| ROC-AUC | 0.5174 | 0.4889 | 0.4966 |
| TPR at FPR of at most 1% | 1.59% | 0.00% | 1.59% |
| MCC | -0.0736 | 0.0497 | 0.0239 |

## 4. Protocol

Each recording gives a 43-D acoustic feature vector, which an encoder maps to a 16-D latent vector and then to
16 concept values (z-score followed by sigmoid). The attacks use these concepts as the attacker-visible inputs.

The script trains a fresh target model on a per-user split: 70% of each user's recordings are training members
and 30% are non-members. Concept normalization statistics are estimated from members only. The training
hyperparameters (learning rate 0.001, triplet weight 2.0, margin 1.0, 200 epochs, KL weight 0.001) and the
per-user KNN rule (k=3, boundary multiplier 0.05, global fallback threshold 0.98) mirror
`LKP_Blow_Acoustic/train.py` and `main.py`.

The first five concept names (`BlowStrength`, `BlowDuration`, `RhythmStability`, `SpectralConsistency`,
`NoiseLevel`) are labels assigned to latent dimensions, not validated physical quantities. The rest are
`Latent_05` to `Latent_15`.

## 5. Attacks

**Model extraction.** The attacker sees 32 values (16 probe concepts and 16 reference concepts) and the LKP
accept/reject decision, and trains a Random Forest surrogate at query budgets of 10, 25, 50 and 100% of the
training pairs, with the split grouped by probe recording. The oracle is the per-user KNN decision rule.
High fidelity shows that the exposed decision boundary can be learned, not that the model parameters or
architecture are recovered.

**Model inversion.** The attacker sees only the 16 concepts and trains a Random Forest decoder from concepts to
the 43 features on auxiliary member pairs. It is tested on held-out non-member recordings. This reconstructs
feature vectors, not audio.

**Membership inference.** The attacker knows a gallery of member concept profiles and picks a threshold on a
labelled calibration set. The score is the negative nearest-neighbour distance to the gallery. This is a
similarity baseline, not a shadow-model attack. Members and non-members come from the same users, and the test
set is small, so the TPR at low FPR is unstable.

## 6. Outputs (`attack_results/`)

| File | Contents |
|---|---|
| `attack_results.json` | all results, configuration and sample counts |
| `attack_results_report.md` | result tables |
| `extraction_query_budget_results.csv`, `model_extraction_metrics.csv` | extraction metrics per query budget |
| `extraction_test_queries.csv` | held-out probe/reference queries and oracle decisions |
| `model_inversion_metrics.csv`, `inversion_per_feature_metrics.csv` | inversion metrics |
| `inversion_reconstructed_features.csv`, `inversion_ground_truth_features.csv` | reconstructed and original features of the non-member test set |
| `model_membership_inference_metrics.csv`, `membership_test_predictions.csv` | membership inference metrics and scores |
| `semantic_concepts_and_ground_truth.csv` | per-recording concepts, features and membership labels (contains local file paths) |
| `target_model.pth`, `concept_normalization.npz` | target model and normalization statistics |

The output folders contain biometric-derived values and local file paths. `.gitignore` excludes them; do not
publish them.
