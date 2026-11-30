"""
CNN version: instead of classifying one bit from its own isolated trace
chunk (what the MLP did), feed the network a whole trace and let it predict
every bit at once. A 1D convolution's receptive field naturally spans
several neighboring bit-chunks, so if a noise burst or correlated leakage
smears across 2-3 adjacent bits (which is exactly what we measured in
analyze.py), the network can use the surrounding context to disambiguate a
bit instead of judging it in total isolation.

Architecture:
  input: full trace for one key, shape (1, n_bits * samples_per_bit)
  -> 3x [Conv1d(kernel=9, padding=4) + ReLU]   (receptive field ~25 samples
                                                 = a few bit-widths)
  -> reshape to (channels, n_bits, samples_per_bit), average over the
     samples_per_bit axis -> one feature vector per bit position
  -> Conv1d(kernel=1) shared across bit positions -> per-bit logit
  -> BCEWithLogits loss against the true bits

Train/test split is by KEY (same as before) so the test keys are fully
unseen during training.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from simulate_leakage import generate_keypair_bits, simulate_trace
from analyze import beta_epsilon_curve, joint_neighbor_correlation


class BitCNN(nn.Module):
    def __init__(self, samples_per_bit, channels=16):
        super().__init__()
        self.samples_per_bit = samples_per_bit
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=9, padding=4), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=9, padding=4), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=9, padding=4), nn.ReLU(),
        )
        self.classifier = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        # x: (batch, 1, n_bits * samples_per_bit)
        feats = self.conv(x)  # (batch, channels, n_bits * samples_per_bit)
        b, c, l = feats.shape
        n_bits = l // self.samples_per_bit
        feats = feats.view(b, c, n_bits, self.samples_per_bit).mean(dim=3)  # (b, c, n_bits)
        logits = self.classifier(feats).squeeze(1)  # (b, n_bits)
        return logits


def make_keylevel_dataset(n_keys, n_bits, samples_per_bit=8, leak_strength=1.0, noise_std=0.15, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_keys, 1, n_bits * samples_per_bit), dtype=np.float32)
    y = np.zeros((n_keys, n_bits), dtype=np.float32)
    for k in range(n_keys):
        bits = generate_keypair_bits(n_bits, rng)
        trace = simulate_trace(bits, samples_per_bit=samples_per_bit,
                                leak_strength=leak_strength, noise_std=noise_std, rng=rng)
        X[k, 0, :] = trace.reshape(-1)
        y[k, :] = bits
    return X, y


def train_cnn(n_keys=500, n_bits=64, samples_per_bit=8, noise_std=0.15, seed=2, epochs=60):
    X, y = make_keylevel_dataset(n_keys, n_bits, samples_per_bit, noise_std=noise_std, seed=seed)
    keys = np.arange(n_keys)
    train_keys, test_keys = train_test_split(keys, test_size=0.25, random_state=seed)

    X_train = torch.tensor(X[train_keys])
    y_train = torch.tensor(y[train_keys])
    X_test = torch.tensor(X[test_keys])
    y_test = torch.tensor(y[test_keys])

    # normalize using train-set stats only
    mean, std = X_train.mean(), X_train.std()
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    model = BitCNN(samples_per_bit=samples_per_bit)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        opt.step()
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        test_logits = model(X_test)
        test_proba = torch.sigmoid(test_logits).numpy()  # (n_test_keys, n_bits)

    y_test_np = y_test.numpy()
    pred = (test_proba >= 0.5).astype(int)
    acc = (pred == y_test_np).mean()

    # flatten into the same "results" dict shape analyze.py expects
    n_test_keys = len(test_keys)
    proba_flat = test_proba.reshape(-1)
    y_flat = y_test_np.reshape(-1)
    pred_flat = pred.reshape(-1)
    key_id_flat = np.repeat(np.arange(n_test_keys), n_bits)
    bit_pos_flat = np.tile(np.arange(n_bits), n_test_keys)

    return {
        "proba": proba_flat,
        "pred": pred_flat,
        "y_test": y_flat,
        "key_id_test": key_id_flat,
        "bit_pos_test": bit_pos_flat,
        "acc": acc,
        "n_bits": n_bits,
    }


if __name__ == "__main__":
    print("Training CNN (whole-trace, context-aware) ...")
    cnn_results = train_cnn()
    print(f"\nCNN held-out per-bit accuracy: {cnn_results['acc']*100:.2f}%")
    print("(MLP baseline from before, same noise level, was 71.90%)\n")

    print("=== CNN: beta/epsilon tradeoff ===")
    thresholds, betas, epsilons, kept_counts = beta_epsilon_curve(cnn_results, thresholds=np.linspace(0.5, 0.99, 10))
    for t, b, e in zip(thresholds, betas, epsilons):
        print(f"threshold={t:.2f}  beta={b:.3f}  epsilon={e:.4f}")

    print("\n=== CNN: joint neighbor-bit error correlation ===")
    joint = joint_neighbor_correlation(cnn_results)
    for k, v in joint.items():
        print(f"{k}: {v}")
    ratio = joint["ratio_measured_over_independent"]
    print(f"\nratio_measured_over_independent = {ratio:.2f} "
          f"(MLP baseline was 1.67 -- lower means the CNN is successfully using\n"
          f"neighboring context to 'absorb' the correlated noise bursts instead of\n"
          f"making correlated mistakes on adjacent bits)")
