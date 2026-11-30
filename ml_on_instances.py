"""
Run the ML side-channel + branch-and-prune recovery pipeline on the SAME toy
RSA instances we factored with Shor. This is the classical-side counterpart:
Shor factors N on a quantum register; here we factor N from ML-recovered noisy
bits of p and q.

Per instance:
  1. Clone device: train a bit-classifier on many random k-bit keys (profiled SCA).
  2. Target: simulate ONE power trace each for the real p and q, classify every
     bit -> predicted value + confidence.
  3. Side information: keep bits with confidence >= threshold (that's beta); the
     ones kept but predicted wrong are the error rate epsilon.
  4. Branch-and-prune those noisy known bits against N -> try to recover p, q.

Honest expectation: these primes are 2-5 bits, so this is a sanity/demo run,
not a meaningful beta/epsilon study (that needs the larger keys from the main
experiments). Mirrors the Shor finding: the toy instances are too small to show
the real effect.
"""
import math
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from simulate_leakage import simulate_trace, generate_keypair_bits
from branch_prune import reconstruct

INSTANCES = [(3, 5, 3), (3, 7, 5), (3, 11, 7), (5, 7, 5), (5, 11, 3),
             (5, 13, 7), (7, 11, 7), (11, 13, 7), (17, 19, 5), (29, 31, 11)]

SPB = 8
NOISE = 0.15


def bits_lsb(x, k):
    return np.array([(x >> i) & 1 for i in range(k)], dtype=np.int8)


def train_clone(k_bits, n_keys=500, seed=0):
    """Profiled training on random k-bit keys (the 'clone device')."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_keys):
        b = generate_keypair_bits(k_bits, rng)
        tr = simulate_trace(b, samples_per_bit=SPB, noise_std=NOISE, rng=rng)
        X.append(tr)
        y.append(b)
    X = np.concatenate(X)
    y = np.concatenate(y)
    scaler = StandardScaler().fit(X)
    clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300,
                        random_state=seed).fit(scaler.transform(X), y)
    return clf, scaler


def attack(clf, scaler, secret, k_bits, rng):
    """One trace of the target key -> per-bit predicted value + confidence."""
    true = bits_lsb(secret, k_bits)
    tr = simulate_trace(true, samples_per_bit=SPB, noise_std=NOISE, rng=rng)
    proba = clf.predict_proba(scaler.transform(tr))[:, 1]
    pred = (proba >= 0.5).astype(int)
    conf = np.maximum(proba, 1 - proba)
    return true, pred, conf


def to_obs(pred, conf, thr):
    """Keep bits with confidence >= thr; others unknown (None)."""
    return [int(pred[i]) if conf[i] >= thr else None for i in range(len(pred))]


if __name__ == "__main__":
    THR = 0.70
    print(f"ML side-channel + branch-and-prune on the Shor instances "
          f"(conf threshold {THR}, one trace/key)\n")
    print(f"{'N':>5} {'p x q':>8} {'kbits':>5} {'beta':>5} {'eps':>5} {'recovered':>9}")

    clones = {}
    n_ok = 0
    for p, q, e in INSTANCES:
        N = p * q
        k = (N.bit_length() + 1) // 2 + 1  # bits wide enough for both primes
        if k not in clones:
            clones[k] = train_clone(k, seed=1)
        clf, scaler = clones[k]
        rng = np.random.default_rng(hash((p, q)) % (2**32))

        tp, pp, cp = attack(clf, scaler, p, k, rng)
        tq, pq, cq = attack(clf, scaler, q, k, rng)

        obs_p = to_obs(pp, cp, THR)
        obs_q = to_obs(pq, cq, THR)

        # beta / epsilon over the kept bits of both primes
        kept = [(o, t) for o, t in list(zip(obs_p, tp)) + list(zip(obs_q, tq))
                if o is not None]
        beta = len(kept) / (2 * k)
        eps = (sum(1 for o, t in kept if o != t) / len(kept)) if kept else 0.0

        rec = reconstruct(N, k, obs_p, obs_q, beam_width=64, assumed_eps=max(eps, 0.05))
        n_ok += rec
        print(f"{N:>5} {f'{p}x{q}':>8} {k:>5} {beta:>5.2f} {eps:>5.2f} "
              f"{'YES' if rec else 'no':>9}")

    print(f"\nRecovered {n_ok}/{len(INSTANCES)} instances from ML-leaked noisy bits.")
    print("(Compare: Shor factored 10/10 quantumly.)")
