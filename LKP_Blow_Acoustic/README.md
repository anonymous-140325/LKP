# LKP for blow-acoustic user authentication

Authenticates a user from a recording of a blowing sound. Each recording is turned into 43 acoustic features
(MFCC means and standard deviations, zero-crossing rate, RMS, spectral centroid), encoded into a 16-D latent
vector, mapped to 16 concept values, and compared with a reference recording through a Gaussian similarity and
a confidence score.

The dataset in `dataset/` has 500 recordings: 50 users, 10 sessions each (sitting and standing).

## Install

```bash
python -m pip install -r ../LKP_Attack_Eval/requirements.txt
```

## Training

Set `MODEL_TYPE` at the top of `train.py`:

| `MODEL_TYPE` | Architecture |
|---|---|
| `"AUTOENCODER"` | autoencoder (AE) |
| `"VAE"` | variational autoencoder |
| `"TRANSFORMER_AUTOENCODER"` | transformer autoencoder (TAE) |

```bash
python train.py
```

This writes the trained model (`autoencoder.pth`, `vae.pth` or `transformer_autoencoder.pth`) in this folder.

## Evaluation

Set `MODEL_TYPE` (the same as in training) and `THRESHOLD_MODE` (`"GLOBAL"` or `"PER_USER"`) at the top of
`main.py`, then run:

```bash
python main.py
```

`train.py` does not fix a random seed, so accuracy, FAR and FRR change slightly from one training run to the
next.

At the end of the simulation, you can see the accuracy reports, such as "Accuracy", "FAR", "FRR" and "EER". The simulation will also report the average evaluation time per sample.