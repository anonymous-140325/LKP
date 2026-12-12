#!/bin/bash
# Export K for each of the eight sepsis students (fold 1) and run the ZKP on each, single-threaded.
# Build first:  go build -o sepsiszkp.exe .   (use  -o sepsiszkp  on Linux/macOS and adjust the call below)
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
for s in tree logreg svm_linear lda gnb random_forest xgboost autoencoder_latent; do
  mkdir -p runs/$s
  echo "=== $s: export" 
  PYTHONIOENCODING=utf-8 "$PY" export_k.py $s 1 runs/$s > runs/$s/export.log 2>&1 || { echo "export failed for $s"; exit 1; }
  tail -2 runs/$s/export.log | head -1
  echo "=== $s: zkp"
  ./sepsiszkp.exe -dir runs/$s -n 30 -threads 1 > runs/$s/zkp.log 2>&1 || { echo "zkp failed for $s"; tail -5 runs/$s/zkp.log; exit 1; }
  grep -E "^(constraints|circuit agrees|setup=|mean prove)" runs/$s/zkp.log
done
echo ALL-DONE
grep -h RESULT runs/*/zkp.log > runs/results.txt
