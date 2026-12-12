# Zero-knowledge proof of LKP inference

Prototype of the mechanism in the paper's inference section, for both use cases. A prover holds a new
input `x'` and shows, with a zkSNARK, that classifying `x'` with the public knowledge `K` gives the
decision `y`, without revealing `x'`. The verifier sees only the verification key, the commitment `C` to
the input, the decision `y` and the proof `π`.

| | |
|---|---|
| Proof system | Groth16 over BLS12-377 ([gnark](https://github.com/Consensys/gnark) v0.14.0, Go) |
| Input commitment | `C = Poseidon2(x', r)` with a random blinding value `r` |
| Public | `K` (built into the circuit), `C`, `y` |
| Private | `x'`, `r` |
| Statement | `C` commits to `x'`, and applying `K` to `x'` gives `y` |

Two folders, one per use case:

| Folder | Computation proven | `K` |
|---|---|---|
| [`Blow/`](Blow) | confidence computation: Gaussian similarity of the probe's concept vector to the enrolled reference, a weighted score, then `score >= threshold` | the reference concept vector (public in the variant reported in the paper) and the global threshold |
| [`Sepsis/`](Sepsis) | rule-list classification: each rule is a conjunction of threshold tests, exactly one rule matches, `y` is that rule's label | the rule list of the student of one fold, for each of the eight architectures |

## Results

Single thread, Dell XPS 15 9510 (11th Gen Intel Core i7-11800H, 64 GB RAM, Windows 11), 30 proofs per
configuration. Setup creates the proving key `pk` and verification key `vk` and runs once per `K`.

Each cell is the range over the architectures of the use case. These are the values of the paper's ZKP
table (the paper gives verification time in seconds, 1 ms = 10^-3 s).

| Use case | Circuits | Number of R1CS constraints | Setup(pk, vk) time (s) | Proof generation time (s) | Proof verification time (ms) | Proof size (bytes) |
|---|---|---|---|---|---|---|
| Blow-acoustic | AE, VAE, TAE (public reference) | 9,388 | 6.2 to 6.6 | 0.28 to 0.29 | 3.1 to 3.3 | 292 |
| Sepsis detection | 8 architectures, fold 1 | 13,484 to 44,179 | 7.0 to 25.5 | 0.42 to 0.91 | 1.8 to 2.1 | 244 |

In general, the circuit size grows with the size of the knowledge object `K`, and so do the setup and proof
generation times, whereas verification time and proof size remain essentially constant for a given circuit
design. The blow-acoustic circuit has the same size for all three architectures, whereas in the sepsis
detection use case the circuit size grows with the number of rules in `K`. Setup is performed once for each
`K`, so a new `K` requires a new setup, but it is not repeated per inference.

The blow-acoustic proofs are 48 bytes larger (292 vs. 244 bytes) because the circuit compares the probe with
the claimed user's enrolled reference using a lookup table (for the Gaussian), whose argument adds one
commitment to the Groth16 proof. The sepsis detection circuit only matches a single input against the rules
of `K` and needs no lookup table.

Raw `RESULT` lines: `Sepsis/results/results.txt`, `Blow/results/results_public_reference.txt`.
`Blow/results/results_committed_reference.txt` is the variant in which the reference is also hidden
behind a commitment (9,769 constraints, 0.32 s to prove, 3.4 to 3.7 ms to verify, 292 bytes).

## Correctness checks

- **Blow:** the circuit uses fixed-point integers and a lookup table for the Gaussian, so it is an
  approximation of the floating-point Python code. Its accept/reject decision differs from Python on
  6 (AE), 0 (VAE) and 10 (TAE) of the 249,500 ordered (probe, reference) pairs. Proofs are verified on
  the pairs closest to the threshold.
- **Sepsis:** the circuit's decision equals the Python student's decision on all 18,672 test stays of
  fold 1, for every one of the eight students. Unit tests (`go test`) cover the value encoding and the
  threshold boundary.
- **Soundness smoke tests:** a proof for a changed decision, a changed commitment or a changed input is
  rejected (4 cases for sepsis, 5 for blow, printed by the program).

## What is and is not proven

Proven: the commitment opens to the private input, and `K` applied to that input gives `y`.

Not proven, and outside the circuit:

- feature extraction and preprocessing (blow: MFCC features, the encoder and the scaling of the latent
  vector to concepts; sepsis: forward fill, lags, median imputation);
- that `K` itself is a faithful distillation of the teacher, or that it protects the training data;
- the blow per-user (KNN) threshold; only the global threshold is implemented.

Prover and verifier are the same Go program in this prototype, so the numbers are computation costs,
not network or deployment costs. A real deployment needs a trusted (or multi-party) setup, and a new
`K` needs a new setup because `K` is part of the circuit.

## Running

Prerequisites: Go (the module files use 1.27), Python with the requirements of the corresponding use
case. Build offline from a populated module cache, or let `go` fetch the modules once.

### Blow-acoustic

1. In `../LKP_Blow_Acoustic/`, train the three models with `train.py` (`MODEL_TYPE` set to
   `AUTOENCODER`, `VAE` and `TRANSFORMER_AUTOENCODER` in turn), so the `.pth` files exist there.
2. From `Blow/`:

```bash
python export_concepts.py                      # writes data/<AE|VAE|TAE>/concepts.csv and conf.csv
go build -o blowzkp.exe .
./blowzkp.exe -model AE -public-ref            # variant reported in the paper
./blowzkp.exe -model AE                         # reference behind a commitment
```

Flags: `-model` AE, VAE or TAE; `-n` number of proofs; `-check` number of pairs run through the full
proof system (half of them closest to the threshold); `-threads`; `-public-ref`.

### Sepsis detection

1. Run steps 1-6 of [`../LKP_Sepsis/run_pipeline.sh`](../LKP_Sepsis/run_pipeline.sh) (needs MIMIC-IV
   access) so the modelling file exists in `LKP_Sepsis/`.
2. From `Sepsis/`:

```bash
go build -o sepsiszkp.exe .
python export_k.py xgboost 1 runs/xgboost          # writes K.json and private/test_inputs.csv
./sepsiszkp.exe -dir runs/xgboost -n 30 -threads 1  # setup, prove, verify, checks
bash run_students.sh                                # all eight students, writes runs/results.txt
go test ./...
```

Flags: `-n` number of proofs, `-check` number of stays compared with Python (0 = all), `-threads`, `-dir`.

## Data use

- **Blow:** `data/` holds concept vectors derived from voice recordings (biometric-derived). Keep local.
- **Sepsis:** `private/test_inputs.csv` holds patient-level MIMIC-IV rows. MIMIC-IV is under a credentialed
  data use agreement that does not allow redistribution, so it is excluded by `.gitignore` and must not
  be shared. `K.json` is derived from the training data and should also stay local unless the agreement
  is checked.
- The code and the aggregate `results/` files contain no patient or speaker records.
