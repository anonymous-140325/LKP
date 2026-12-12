"""
train.py

Trains the selected encoder (AE, VAE or transformer autoencoder) on the 43-D
acoustic features with a reconstruction loss plus a hard-negative triplet loss:

  total_loss = MSE(recon, x) + LAMBDA_T * triplet(latent, user)
               (+ VAE_KL_WEIGHT * KL for the VAE)
"""

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from time import perf_counter

from model_factory import create_model, default_model_path
from variational_autoencoder import VariationalAutoencoder


# -------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------

EPOCHS   = 200

# --- Triplet loss ---
LAMBDA_T = 2.0    # weight of the triplet loss
MARGIN   = 1.0    # minimum gap between anchor-positive and anchor-negative distance

# --- Optimiser ---
LR       = 0.001  # Adam learning rate

MODEL_TYPE = "AUTOENCODER"
# Use the same model type in main.py when evaluating this checkpoint.
# Options:
#   "AUTOENCODER"             — feed-forward deterministic autoencoder
#   "VAE"                     — variational autoencoder (mean latent vector)
#   "TRANSFORMER_AUTOENCODER" — self-attention encoder over acoustic features
VAE_KL_WEIGHT = 0.001

# -------------------------------------------------------
# TRIPLET LOSS
# -------------------------------------------------------

class TripletLoss(nn.Module):
    """
    Hard-negative triplet loss.

    For each anchor i:
      - hardest positive: same-user sample with maximum distance
      - hardest negative: different-user sample with minimum distance

    Loss = mean over all anchors of:
      max(0,  d(anchor, hardest_positive)
            - d(anchor, hardest_negative)
            + margin)

    Parameters
    ----------
    margin : float
        Minimum required separation between positive and negative
        distances.
    """

    def __init__(self, margin=MARGIN):
        super().__init__()
        self.margin = margin

    def forward(self, latent, labels):
        """
        Parameters
        ----------
        latent : (N, latent_dim) tensor
        labels : (N,) long tensor
        """
        n    = latent.shape[0]
        loss = torch.zeros(1, requires_grad=False)
        loss = loss.clone()
        count = 0

        for i in range(n):

            anchor = latent[i]
            label  = labels[i]

            # squared distances from anchor to all other samples
            dists = ((latent - anchor) ** 2).sum(dim=1)

            # hardest positive: same user, furthest away
            pos_mask    = (labels == label)
            pos_mask[i] = False
            if pos_mask.sum() == 0:
                continue
            d_pos = dists[pos_mask].max()

            # hardest negative: different user, closest
            neg_mask = (labels != label)
            if neg_mask.sum() == 0:
                continue
            d_neg = dists[neg_mask].min()

            triplet = torch.clamp(d_pos - d_neg + self.margin, min=0.0)
            loss    = loss + triplet
            count  += 1

        return loss / max(count, 1)


# -------------------------------------------------------
# TRAINING
# -------------------------------------------------------

def train_autoencoder(X, user_labels, epochs=EPOCHS, model_type=MODEL_TYPE):
    """
    Parameters
    ----------
    X           : np.ndarray (N, 43)   feature matrix
    user_labels : list of str (N,)     user identity per sample
    epochs      : int

    Returns
    -------
    model : trained selected autoencoder architecture
    """

    # --- encode string labels to integer indices ---
    unique_users  = sorted(set(user_labels))
    user_to_idx   = {u: i for i, u in enumerate(unique_users)}
    label_indices = [user_to_idx[u] for u in user_labels]
    num_users     = len(unique_users)

    X_tensor     = torch.FloatTensor(X)
    label_tensor = torch.LongTensor(label_indices)
    latent_dim   = 16

    # --- model and losses ---
    model         = create_model(
        model_type, input_dim=X.shape[1], latent_dim=latent_dim
    )
    mse_criterion = nn.MSELoss()

    triplet_loss  = TripletLoss(margin=MARGIN)
    optimizer     = optim.Adam(model.parameters(), lr=LR)

    print(f"\n[INFO] Model     : {model_type}")
    print(f"[INFO] Training  : {epochs} epochs")
    print(f"[INFO] Users     : {num_users}")
    print(f"[INFO] Samples   : {len(X)}")
    print(f"[INFO] Loss      : MSE + TripletLoss")
    print(f"[INFO] lambda_t  : {LAMBDA_T}")
    print(f"[INFO] margin    : {MARGIN}")
    print()

    training_start = perf_counter()

    for epoch in range(epochs):

        optimizer.zero_grad()

        # forward pass
        if isinstance(model, VariationalAutoencoder):
            recon, latent, logvar = model(X_tensor)
            loss_kl = -0.5 * torch.mean(
                1 + logvar - latent.pow(2) - logvar.exp()
            )
        else:
            latent = model.encode(X_tensor)
            recon = model.decode(latent)
            loss_kl = torch.zeros((), device=X_tensor.device)

        loss_recon   = mse_criterion(recon, X_tensor)
        loss_triplet = triplet_loss(latent, label_tensor)
        loss_total   = (
            loss_recon + LAMBDA_T * loss_triplet + VAE_KL_WEIGHT * loss_kl
        )

        # backward pass
        loss_total.backward()
        optimizer.step()

        # --- logging ---
        triplet_weighted = LAMBDA_T * loss_triplet.item()
        recon_pct        = loss_recon.item()    / (loss_total.item() + 1e-8) * 100
        triplet_pct      = triplet_weighted     / (loss_total.item() + 1e-8) * 100

        print(
            f"Epoch {epoch + 1:>4}: "
            f"total={loss_total.item():.6f}  "
            f"recon={loss_recon.item():.6f} ({recon_pct:.1f}%)  "
            f"triplet={loss_triplet.item():.6f} "
            f"[weighted={triplet_weighted:.6f} ({triplet_pct:.1f}%)]"
            + (f"  kl={loss_kl.item():.6f}"
               if isinstance(model, VariationalAutoencoder) else "")
        )

    training_time = perf_counter() - training_start

    model_path = default_model_path(model_type)
    torch.save(model.state_dict(), model_path)

    print(f"\n[INFO] Overall training time: {training_time:.4f} seconds")

    return model


# -------------------------------------------------------
# ENTRY POINT
# -------------------------------------------------------

if __name__ == "__main__":

    print("Training autoencoder with triplet loss...")

    from dataset_loader     import load_dataset
    from feature_extraction import extract_features

    audio_paths, labels = load_dataset("dataset")

    features = []
    for path in audio_paths:
        features.append(extract_features(path))

    X = np.array(features)

    print(f"\nFeature matrix shape : {X.shape}")
    print(f"Users                : {len(set(labels))}")

    model = train_autoencoder(X, labels, epochs=EPOCHS, model_type=MODEL_TYPE)

    print("\nTraining complete.")
    print(f"Saved: {default_model_path(MODEL_TYPE)}")
