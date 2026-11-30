"""Train the side-channel bit classifier and save it to disk as model.joblib.

Run:  python3 train_and_save.py
Loads back with:
    import joblib
    bundle = joblib.load("model.joblib")
    clf, scaler = bundle["clf"], bundle["scaler"]
"""
import joblib
from train_classifier import build_and_train

if __name__ == "__main__":
    res = build_and_train(n_keys=500, n_bits=64, noise_std=0.15, seed=2)
    joblib.dump({"clf": res["clf"], "scaler": res["scaler"],
                 "meta": {"n_bits": 64, "noise_std": 0.15,
                          "samples_per_bit": 8, "heldout_accuracy": res["acc"]}},
                "model.joblib")
    print(f"Saved model.joblib  (held-out per-bit accuracy {res['acc']*100:.2f}%)")
