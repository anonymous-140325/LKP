"""Export concept vectors and Python decisions of the blow models for the ZKP prototype.

Uses the code, recordings and trained models (*.pth) in ../../LKP_Blow_Acoustic. Run train.py there
first for each of the three models (AUTOENCODER, VAE, TRANSFORMER_AUTOENCODER); nothing there is modified.

Run with an environment that has the LKP_Blow_Acoustic requirements (librosa, torch):
    python export_concepts.py

Writes, for each model AE / VAE / TAE, in data/<model>/ next to this script:
    concepts.csv  user + the 16 concept values of each of the 500 recordings
    conf.csv      500 x 500 Python confidence for every ordered (probe, reference) pair
Biometric-derived data: keep local.
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "LKP_Blow_Acoustic"
os.chdir(SRC)  # the blow code uses relative paths (dataset, *.pth)
sys.path.insert(0, str(SRC))

import torch  # noqa: E402

torch.set_num_threads(1)

from concept_mapper import map_concepts  # noqa: E402
from dataset_loader import load_dataset  # noqa: E402
from feature_extraction import extract_features  # noqa: E402
from knowledge_matcher import match_profile  # noqa: E402
from model_factory import create_model, default_model_path  # noqa: E402
from rule_engine import evaluate_rules  # noqa: E402

MODELS = [("AE", "AUTOENCODER"), ("VAE", "VAE"), ("TAE", "TRANSFORMER_AUTOENCODER")]


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


with quiet():
    paths, labels = load_dataset("dataset")
    features = [extract_features(p) for p in paths]
print(f"{len(paths)} recordings, {len(set(labels))} users", flush=True)

for short, model_type in MODELS:
    model = create_model(model_type, input_dim=43, latent_dim=16)
    model.load_state_dict(torch.load(default_model_path(model_type), map_location="cpu"))
    model.eval()

    latents = []
    for f in features:
        with torch.no_grad():
            latents.append(model.encode(torch.tensor(f, dtype=torch.float32).unsqueeze(0)).squeeze().numpy())
    latents = np.array(latents)
    mean, std = latents.mean(axis=0), latents.std(axis=0) + 1e-8  # as in main.py

    with quiet():
        concepts = [map_concepts(z, mean, std) for z in latents]
    values = np.array([list(c.values()) for c in concepts])  # keys follow latent index order
    assert values.shape == (len(paths), 16)

    n = len(paths)
    conf = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                sim, scores = match_profile(concepts[i], concepts[j], verbose=False)
                conf[i, j] = evaluate_rules(scores, sim, verbose=False)

    out = HERE / "data" / short
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "concepts.csv", "w", encoding="utf-8") as fh:
        fh.write("user," + ",".join(f"c{k}" for k in range(16)) + "\n")
        for u, row in zip(labels, values):
            fh.write(u + "," + ",".join(f"{v:.17g}" for v in row) + "\n")
    np.savetxt(out / "conf.csv", conf, delimiter=",", fmt="%.17g")
    accepted = int((conf >= 0.98).sum())
    print(f"{short}: wrote {out}  pairs accepted at 0.98 = {accepted}", flush=True)
