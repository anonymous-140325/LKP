# LKP: Latent Knowledge Programming (anonymous code submission)

Code for the paper's evaluation: the two use cases, the zero-knowledge proof of inference and the attack
evaluation. In LKP, a teacher model is distilled into a surrogate decision tree, the tree is exported as an
if/then rule list `K`, and a student classifies new inputs with `K` alone. Each of the four folders covers one
part of the evaluation and has its own README.

| Folder | Part of the evaluation | What it does | Data |
|---|---|---|---|
| [`LKP_Blow_Acoustic/`](LKP_Blow_Acoustic) | Blow-acoustic use case | Authenticates a user from a recording of a blowing sound. 43 audio features are encoded by an autoencoder, a variational autoencoder or a transformer autoencoder into a 16-D latent vector and mapped to concept values. A probe recording is compared with a reference recording through a Gaussian similarity and a confidence score, and accepted under a global or per-user threshold. | 500 recordings from 50 users, included in `dataset/` |
| [`LKP_Sepsis/`](LKP_Sepsis) | Sepsis detection use case | Builds a cohort and Sepsis-3 labels from MIMIC-IV, takes one snapshot per stay, and trains eight teacher architectures with 5-fold patient-grouped cross-validation. Each teacher is distilled into a decision-tree student and exported as `K`. `results/` holds accuracy, AUROC, AUPRC and timing. Needs PostgreSQL. | MIMIC-IV v3.1 (credentialed access, **not included**) |
| [`ZKP_Implementation/`](ZKP_Implementation) | Zero-knowledge proof of inference | Proves that applying the public `K` to a committed private input gives the decision (Groth16 over BLS12-377 with gnark, Poseidon2 commitment), for both use cases. Written in Go. | exports of the two use cases |
| [`LKP_Attack_Eval/`](LKP_Attack_Eval) | Attack evaluation | Runs model extraction, model inversion and membership inference against the blow-acoustic models. | the blow-acoustic recordings |

## How the folders relate

1. `LKP_Sepsis` and `LKP_Blow_Acoustic` produce the knowledge `K` and the accuracy and timing results of
   each use case.
2. `ZKP_Implementation` takes `K` and test inputs from those two folders (through `export_k.py` and
   `export_concepts.py`) and measures the cost of proving an inference with it.
3. `LKP_Attack_Eval` imports the pipeline modules and the dataset of `LKP_Blow_Acoustic` and trains its own
   target model.

## Data and privacy

- **MIMIC-IV** is distributed by PhysioNet under a credentialed data use agreement. No MIMIC-IV data,
  and nothing derived from individual patients, is in this repository. `LKP_Sepsis` regenerates its files
  from the user's own PhysioNet access, and its `.gitignore` excludes them.
- The blow-acoustic recordings and the concept vectors derived from them are biometric data. The
  recordings are provided in `LKP_Blow_Acoustic/dataset/` for reproduction. The derived concept files
  written by `ZKP_Implementation` and the outputs of
  `LKP_Attack_Eval` are excluded by their `.gitignore` files.

## Quick start

```bash
# Blow-acoustic authentication
cd LKP_Blow_Acoustic && pip install -r ../LKP_Attack_Eval/requirements.txt && python train.py && python main.py

# Sepsis detection (needs MIMIC-IV in PostgreSQL, see LKP_Sepsis/README.md)
cd LKP_Sepsis && pip install -r requirements.txt && bash run_pipeline.sh

# Zero-knowledge proof of inference (see ZKP_Implementation/README.md)
cd ZKP_Implementation/Sepsis && go build -o sepsiszkp.exe . && bash run_students.sh

# Attack evaluation
cd LKP_Attack_Eval && pip install -r requirements.txt && python attack_evaluation.py
```

Run each command from the top-level folder. The blow-acoustic folder selects its encoder
(`MODEL_TYPE`) and threshold mode (`THRESHOLD_MODE`) with constants at the top of `train.py` and `main.py`.
