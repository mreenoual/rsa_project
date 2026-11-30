"""
Train a bit-classifier on simulated RSA power-trace leakage.

Pipeline (profiled SCA, as discussed):
  1. Generate a labeled training set from the "clone device" (known keys).
  2. Train a classifier: trace chunk -> P(bit = 1).
  3. Evaluate on a held-out "target device" set (same simulator, different
     random keys/noise draw -- stands in for an unseen target).
  4. Report:
       - overall per-bit accuracy
       - per-bit CONFIDENCE (predicted probability) -> this is what lets us
         later sweep a threshold and trade off beta (fraction of bits kept)
         against epsilon (error rate among kept bits)
       - JOINT confidence between neighboring bits: are errors on bit i and
         bit i+1 correlated, or independent?
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from simulate_leakage import generate_dataset


def build_and_train(
    n_keys=400,
    n_bits=64,
    samples_per_bit=8,
    leak_strength=1.0,
    noise_std=1.0,
    seed=0,
):
    X, y, key_id, bit_pos = generate_dataset(
        n_keys=n_keys,
        n_bits=n_bits,
        samples_per_bit=samples_per_bit,
        leak_strength=leak_strength,
        noise_std=noise_std,
        seed=seed,
    )

    # Split by KEY, not by individual bit chunk -- otherwise bits from the
    # same exponentiation leak into both train and test (unrealistically
    # easy). This mirrors "train on clone device keys, attack new target
    # keys."
    unique_keys = np.unique(key_id)
    train_keys, test_keys = train_test_split(unique_keys, test_size=0.25, random_state=seed)

    train_mask = np.isin(key_id, train_keys)
    test_mask = np.isin(key_id, test_keys)

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    key_id_test, bit_pos_test = key_id[test_mask], bit_pos[test_mask]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=300,
        random_state=seed,
    )
    clf.fit(X_train_s, y_train)

    proba = clf.predict_proba(X_test_s)[:, 1]  # P(bit = 1)
    pred = (proba >= 0.5).astype(int)
    acc = (pred == y_test).mean()

    return {
        "clf": clf,
        "scaler": scaler,
        "X_test": X_test,
        "y_test": y_test,
        "proba": proba,
        "pred": pred,
        "acc": acc,
        "key_id_test": key_id_test,
        "bit_pos_test": bit_pos_test,
        "n_bits": n_bits,
    }


if __name__ == "__main__":
    results = build_and_train()
    print(f"Held-out per-bit accuracy: {results['acc']*100:.2f}%")
    print(f"Test set size: {len(results['y_test'])} bit-chunks "
          f"from {len(np.unique(results['key_id_test']))} held-out keys")

    # quick look at confidence distribution
    conf = np.maximum(results["proba"], 1 - results["proba"])  # confidence in chosen label
    print(f"Mean confidence: {conf.mean():.3f}, median: {np.median(conf):.3f}")
