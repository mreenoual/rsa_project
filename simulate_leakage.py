"""
Synthetic power-trace leakage simulator for RSA square-and-multiply exponentiation.

Model: during modular exponentiation, each exponent bit controls whether an
extra "multiply" step runs (bit=1) in addition to the "square" step that
always runs (bit=0 or 1). We model the *power leakage* of each step as the
Hamming weight (popcount) of the intermediate value being processed, which
is the standard first-order leakage model used in real side-channel analysis
(Hamming-weight model), plus Gaussian measurement noise.

For each bit we emit a short "trace chunk" (a small window of leakage
samples around the square step and, if present, the multiply step) so the
chunk's shape differs depending on whether a multiply happened.

This gives us: for bit=1, two leakage events (square + multiply) close
together; for bit=0, just one (square only, then "padding" samples that
are just noise). A real device may run constant-time code that pads the
0-case to look identical in *timing* but may still differ in instantaneous
*power*, which is exactly what SPA/CPA-style attacks exploit. We simulate
a configurable leak strength so we can dial the problem from "trivial" to
"hard", mimicking real masking/hiding countermeasures.
"""
import random
import numpy as np


def popcount(x: int) -> int:
    return bin(x).count("1")


def generate_keypair_bits(n_bits: int, rng: np.random.Generator) -> np.ndarray:
    """Return a random n_bits-length bit array representing a secret exponent
    (stand-in for d or p+q — we only care about bit patterns here, not an
    actual valid RSA key)."""
    return rng.integers(0, 2, size=n_bits, dtype=np.int8)


def simulate_trace(
    bits: np.ndarray,
    modulus_bits: int = 256,
    samples_per_bit: int = 8,
    leak_strength: float = 1.0,
    noise_std: float = 1.0,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Simulate a power trace for one full square-and-multiply exponentiation.

    Returns an array of shape (len(bits), samples_per_bit): one leakage
    "chunk" per exponent bit.

    Each chunk has two sub-events modeled as Gaussian bumps:
      - a "square" bump, always present, centered early in the chunk
      - a "multiply" bump, present only if bit == 1, centered later in the
        chunk

    The bump heights are driven by the Hamming weight of a running
    pseudo-intermediate value (so different runs/keys have realistically
    varying leakage magnitude, not just a flat two-level signal), scaled by
    leak_strength (1.0 = clean textbook leak, lower = more hidden by
    countermeasures), with additive Gaussian noise on every sample.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(bits)
    trace = np.zeros((n, samples_per_bit), dtype=np.float64)

    # A toy "running intermediate value" to source Hamming-weight leakage
    # from (not real modexp state, just something that evolves per step so
    # leakage magnitude varies realistically across the trace).
    state = random.getrandbits(modulus_bits)  # numpy can't sample ints this large

    x = np.arange(samples_per_bit)
    square_center = samples_per_bit * 0.3
    mult_center = samples_per_bit * 0.7
    width = max(samples_per_bit / 6.0, 0.5)

    for i, b in enumerate(bits):
        # square step always happens
        state = (state * state) % (2**modulus_bits)
        square_leak = popcount(state & ((1 << 16) - 1)) / 16.0  # normalize 0..1
        trace[i] += leak_strength * square_leak * np.exp(-((x - square_center) ** 2) / (2 * width**2))

        if b == 1:
            # multiply step only happens on a 1-bit
            state = (state * 3) % (2**modulus_bits)  # stand-in "multiply"
            mult_leak = popcount(state & ((1 << 16) - 1)) / 16.0
            trace[i] += leak_strength * mult_leak * np.exp(-((x - mult_center) ** 2) / (2 * width**2))

        trace[i] += rng.normal(0, noise_std, size=samples_per_bit)

    return trace


def generate_dataset(
    n_keys: int,
    n_bits: int,
    samples_per_bit: int = 8,
    leak_strength: float = 1.0,
    noise_std: float = 1.0,
    seed: int = 0,
):
    """
    Generate n_keys simulated exponentiations of n_bits each.

    Returns:
        X: (n_keys * n_bits, samples_per_bit) trace chunks
        y: (n_keys * n_bits,) true bit labels
        key_id: (n_keys * n_bits,) which key each chunk came from (for
                grouping bits back into sequences, e.g. for the joint/
                neighboring-bit correlation analysis)
        bit_pos: (n_keys * n_bits,) position of the bit within its key
    """
    rng = np.random.default_rng(seed)
    all_X, all_y, all_key_id, all_bit_pos = [], [], [], []

    for k in range(n_keys):
        bits = generate_keypair_bits(n_bits, rng)
        trace = simulate_trace(
            bits,
            samples_per_bit=samples_per_bit,
            leak_strength=leak_strength,
            noise_std=noise_std,
            rng=rng,
        )
        all_X.append(trace)
        all_y.append(bits)
        all_key_id.append(np.full(n_bits, k, dtype=np.int32))
        all_bit_pos.append(np.arange(n_bits, dtype=np.int32))

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    key_id = np.concatenate(all_key_id, axis=0)
    bit_pos = np.concatenate(all_bit_pos, axis=0)
    return X, y, key_id, bit_pos


if __name__ == "__main__":
    X, y, key_id, bit_pos = generate_dataset(n_keys=5, n_bits=16, seed=1)
    print("X shape:", X.shape, "y shape:", y.shape)
    print("Example chunk for bit=0:\n", X[np.where(y == 0)[0][0]].round(2))
    print("Example chunk for bit=1:\n", X[np.where(y == 1)[0][0]].round(2))
