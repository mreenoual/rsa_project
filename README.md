# RSA Side-Channel Key Recovery — code

ML side-channel pipeline for recovering RSA keys from (simulated) power-trace
leakage, plus the branch-and-prune reconstructor and supporting experiments.

## Files

| File | What it does |
|---|---|
| `simulate_leakage.py` | Synthetic power-trace simulator for square-and-multiply RSA (Hamming-weight leakage + Gaussian noise). |
| `train_classifier.py` | Trains the bit classifier (scikit-learn MLP), profiled train/test split by key. |
| `train_cnn.py` | 1D-CNN version (PyTorch) that reads a whole trace at once. |
| `train_and_save.py` | Trains the classifier and writes `model.joblib`. |
| `analyze.py` | beta/epsilon confidence-threshold sweep + neighboring-bit error-correlation check. |
| `branch_prune.py` | Heninger–Shacham branch-and-prune key reconstruction from noisy partial bits; scattered-vs-clustered error experiment. |
| `plot_threshold.py` | Recovery-vs-beta sweep, scattered vs clustered (produces the threshold plot). |
| `ml_on_instances.py` | Runs the full ML + branch-and-prune pipeline on the 10 toy RSA instances. |
| `shor_truncation.py` | Quantum side: register-truncation cost study on Qrisp's Shor order-finding. |
| `model.joblib` | A trained classifier + scaler (created by `train_and_save.py`). |

## Setup

```
pip install numpy scikit-learn matplotlib joblib
pip install torch            # for train_cnn.py
pip install qrisp            # for shor_truncation.py (optional)
```

## Quick start

```
python3 train_and_save.py      # train + save the model
python3 analyze.py             # beta/epsilon curve + error-correlation finding
python3 plot_threshold.py      # scattered vs clustered recovery curve
python3 ml_on_instances.py     # full pipeline on the 10 RSA instances
```

## Key results

- Classifier recovers ~72% of key bits per trace at a realistic noise level.
- Errors on neighboring bits are correlated (~1.7x more co-occurrence than
  independent errors would predict) — the independent-error assumption used in
  the partial-key-recovery literature does not hold for this leakage.
- Error *structure* shifts the recovery threshold: at high known-fraction,
  clustered errors make recovery plateau while scattered errors keep improving.
