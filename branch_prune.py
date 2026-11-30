"""
Heninger-Shacham branch-and-prune reconstruction of RSA primes from noisy
partial bits -- and a test of whether SCATTERED vs CLUSTERED errors change
the practical recovery threshold.

Why this algorithm: it is the standard classical tool for reconstructing an
RSA key from a random/noisy fraction of its bits (the result cited in the
report's Section 3.3, Heninger-Shacham CRYPTO 2009). Unlike Coppersmith, it
ingests per-bit observations directly, so the *structure* of the errors --
not just their rate -- feeds straight into it. That makes it the right probe
for the clustering we measured in the CNN/MLP step.

Setup:
  N = p*q, with p,q k-bit odd primes. N is public.
  The side channel yields noisy observations of the bits of p and q, from the
  LSB up: each bit is "known" with probability beta, and a known bit is
  flipped (wrong) with probability epsilon.

Reconstruction (beam search):
  Process bit position i upward. Low i bits of p and q are fixed along a path.
  The constraint p*q = N forces, at each position, p_i XOR q_i to a known
  value, so each path spawns exactly 2 valid children. We score each child by
  agreement with the (noisy) observations and keep the top-W paths. The true
  path survives iff its cumulative agreement stays in the top W despite the
  errors -- which is exactly where error *structure* matters.

Error models (matched expected rate epsilon among known bits):
  scattered : each known bit flipped independently w.p. epsilon
  clustered : a 2-state burst (Gilbert-Elliott) chain with the same
              stationary flip rate but errors bunched into runs
"""
import random


# ---------- small RSA key generation (pure Python) ----------

def _is_probable_prime(n, rounds=12):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _random_prime(bits, rng):
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1  # top bit + odd
        if _is_probable_prime(cand):
            return cand


def make_rsa(k_bits, seed):
    rng = random.Random(seed)
    p = _random_prime(k_bits, rng)
    q = _random_prime(k_bits, rng)
    return p, q, p * q


# ---------- observation model ----------

def _bits_lsb(x, length):
    return [(x >> i) & 1 for i in range(length)]


def _error_mask_scattered(length, epsilon, rng):
    return [1 if rng.random() < epsilon else 0 for _ in range(length)]


def _error_mask_clustered(length, epsilon, mean_burst, rng):
    """Gilbert-Elliott: 'bad' (error) state persists, giving bursts. Transition
    probs set so the stationary error probability equals epsilon and the mean
    burst length equals mean_burst."""
    if epsilon <= 0:
        return [0] * length
    p_bad_to_good = 1.0 / mean_burst          # leave bad state
    # stationary P(bad) = p_g2b / (p_g2b + p_b2g) = epsilon  ->  solve p_g2b
    p_good_to_bad = (epsilon * p_bad_to_good) / (1.0 - epsilon)
    mask = []
    bad = rng.random() < epsilon
    for _ in range(length):
        mask.append(1 if bad else 0)
        if bad:
            if rng.random() < p_bad_to_good:
                bad = False
        else:
            if rng.random() < p_good_to_bad:
                bad = True
    return mask


def observe(secret, length, beta, epsilon, rng, mode="scattered", mean_burst=6):
    """Return a list obs[i] in {0,1,None}: None = unknown, else the (possibly
    wrong) observed bit value."""
    true_bits = _bits_lsb(secret, length)
    known = [1 if rng.random() < beta else 0 for _ in range(length)]
    if mode == "scattered":
        err = _error_mask_scattered(length, epsilon, rng)
    else:
        err = _error_mask_clustered(length, epsilon, mean_burst, rng)
    obs = []
    for i in range(length):
        if not known[i]:
            obs.append(None)
        else:
            b = true_bits[i]
            if err[i]:
                b ^= 1
            obs.append(b)
    realized_err = (sum(e for e, k in zip(err, known) if k)
                    / max(1, sum(known)))
    return obs, realized_err


# ---------- branch-and-prune beam search ----------

import math


def reconstruct(N, k_bits, obs_p, obs_q, beam_width=16, assumed_eps=0.05):
    """Return True if the true p is recovered (some beam path divides N)."""
    length = k_bits
    log_hit = math.log(1.0 - assumed_eps)
    log_miss = math.log(max(assumed_eps, 1e-6))

    def score_bit(obs_val, cand_val):
        if obs_val is None:
            return 0.0
        return log_hit if obs_val == cand_val else log_miss

    # path = (P, Q, score); after bit 0 both are 1 (odd primes)
    s0 = score_bit(obs_p[0], 1) + score_bit(obs_q[0], 1)
    beam = [(1, 1, s0)]

    for i in range(1, length):
        bit_N = (N >> i) & 1
        children = []
        for (P, Q, sc) in beam:
            bit_PQ = ((P * Q) >> i) & 1
            rhs = bit_N ^ bit_PQ  # p_i XOR q_i must equal this
            for p_i in (0, 1):
                q_i = rhs ^ p_i
                nP = P | (p_i << i)
                nQ = Q | (q_i << i)
                nsc = sc + score_bit(obs_p[i], p_i) + score_bit(obs_q[i], q_i)
                children.append((nP, nQ, nsc))
        children.sort(key=lambda t: t[2], reverse=True)
        beam = children[:beam_width]

    for (P, Q, sc) in beam:
        if P > 1 and N % P == 0:
            return True
    return False


# ---------- experiment ----------

def success_rate(k_bits, beta, epsilon, mode, n_trials=60,
                 beam_width=16, mean_burst=6, base_seed=0):
    wins = 0
    realized = []
    for t in range(n_trials):
        seed = base_seed + t * 101 + 7
        p, q, N = make_rsa(k_bits, seed)
        rng = random.Random(seed * 13 + 1)
        obs_p, e1 = observe(p, k_bits, beta, epsilon, rng, mode, mean_burst)
        obs_q, e2 = observe(q, k_bits, beta, epsilon, rng, mode, mean_burst)
        realized.append((e1 + e2) / 2)
        if reconstruct(N, k_bits, obs_p, obs_q, beam_width, assumed_eps=max(epsilon, 0.02)):
            wins += 1
    return wins / n_trials, (sum(realized) / len(realized))


if __name__ == "__main__":
    K = 64
    print(f"RSA primes: {K}-bit each (N = {2*K}-bit). Beam width 16, 60 trials/cell.\n")

    # sanity: error-free, enough bits -> should always work
    sr, _ = success_rate(K, beta=0.6, epsilon=0.0, mode="scattered", n_trials=30)
    print(f"[sanity] beta=0.60 epsilon=0.00 scattered -> success {sr*100:.0f}%  (expect ~100%)")

    print("\nSweep beta at epsilon=0.10, scattered vs clustered (mean burst 6):")
    print(f"{'beta':>6} | {'scattered':>10} | {'clustered':>10} | realized eps (sc/cl)")
    for beta in [0.40, 0.45, 0.50, 0.55, 0.60, 0.70]:
        sr_s, es = success_rate(K, beta, 0.10, "scattered", n_trials=60)
        sr_c, ec = success_rate(K, beta, 0.10, "clustered", n_trials=60, mean_burst=6)
        print(f"{beta:>6.2f} | {sr_s*100:>9.0f}% | {sr_c*100:>9.0f}% | {es:.3f} / {ec:.3f}")
