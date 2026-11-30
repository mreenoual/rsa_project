"""
Two analyses on top of the trained classifier:

(A) beta / epsilon tradeoff curve
    Sweep a confidence threshold t. Keep only bits where the model's
    confidence >= t ("I trust this guess"). As t rises:
      - beta (fraction of all bits we keep) shrinks
      - epsilon (error rate among the KEPT bits) should shrink too
    This is the curve you hand to the classical/quantum cost pipelines in
    the report (Section 6.1/8): for a chosen operating point, read off
    (beta, epsilon) and feed it into the Coppersmith / register-truncation
    code.

(B) joint confidence between neighboring bits
    Are errors on bit i and bit i+1 (within the same key) independent, or
    correlated? We compare:
      P(both wrong)                      [measured]
      P(bit i wrong) * P(bit i+1 wrong)  [what independence would predict]
    If measured >> predicted, errors cluster together (e.g. from a noise
    burst or trace misalignment smearing across adjacent chunks), and the
    report's "random scattered error" assumption (Heninger-Shacham style)
    would be too optimistic for this error source.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_classifier import build_and_train


def beta_epsilon_curve(results, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.5, 0.99, 25)

    proba = results["proba"]
    y_test = results["y_test"]
    confidence = np.maximum(proba, 1 - proba)
    pred = (proba >= 0.5).astype(int)
    is_wrong = (pred != y_test)

    betas, epsilons, kept_counts = [], [], []
    total = len(y_test)
    for t in thresholds:
        keep = confidence >= t
        n_keep = keep.sum()
        if n_keep == 0:
            betas.append(0.0)
            epsilons.append(np.nan)
            kept_counts.append(0)
            continue
        beta = n_keep / total
        eps = is_wrong[keep].mean()
        betas.append(beta)
        epsilons.append(eps)
        kept_counts.append(n_keep)

    return np.array(thresholds), np.array(betas), np.array(epsilons), np.array(kept_counts)


def joint_neighbor_correlation(results):
    pred = results["pred"]
    y_test = results["y_test"]
    key_id = results["key_id_test"]
    bit_pos = results["bit_pos_test"]
    is_wrong = (pred != y_test).astype(int)

    # Build per-key, bit-position-ordered error sequences
    order = np.lexsort((bit_pos, key_id))
    key_id_o = key_id[order]
    bit_pos_o = bit_pos[order]
    wrong_o = is_wrong[order]

    pair_both_wrong = 0
    pair_total = 0
    p_wrong_i_list = []
    p_wrong_j_list = []

    # walk sequentially; a "neighbor pair" is (bit_pos, bit_pos+1) within the
    # same key
    for idx in range(len(wrong_o) - 1):
        if key_id_o[idx] == key_id_o[idx + 1] and bit_pos_o[idx + 1] == bit_pos_o[idx] + 1:
            pair_total += 1
            if wrong_o[idx] == 1 and wrong_o[idx + 1] == 1:
                pair_both_wrong += 1
            p_wrong_i_list.append(wrong_o[idx])
            p_wrong_j_list.append(wrong_o[idx + 1])

    p_wrong_i_list = np.array(p_wrong_i_list)
    p_wrong_j_list = np.array(p_wrong_j_list)

    measured_joint = pair_both_wrong / pair_total
    p_i = p_wrong_i_list.mean()
    p_j = p_wrong_j_list.mean()
    independence_prediction = p_i * p_j

    # also a simple correlation coefficient between the two error-indicator
    # sequences, as a second, standard way to see the same effect
    if p_wrong_i_list.std() > 0 and p_wrong_j_list.std() > 0:
        corr = np.corrcoef(p_wrong_i_list, p_wrong_j_list)[0, 1]
    else:
        corr = 0.0

    return {
        "n_pairs": pair_total,
        "p_bit_i_wrong": p_i,
        "p_bit_j_wrong": p_j,
        "measured_P(both_wrong)": measured_joint,
        "independence_predicts": independence_prediction,
        "ratio_measured_over_independent": measured_joint / independence_prediction if independence_prediction > 0 else np.nan,
        "pearson_corr_of_errors": corr,
    }


if __name__ == "__main__":
    print("Training classifier on realistic noise level (noise_std=0.15)...")
    results = build_and_train(n_keys=500, n_bits=64, noise_std=0.15, leak_strength=1.0, seed=2)
    print(f"Baseline per-bit accuracy: {results['acc']*100:.2f}%\n")

    print("=== (A) beta/epsilon tradeoff ===")
    thresholds, betas, epsilons, kept_counts = beta_epsilon_curve(results)
    for t, b, e, n in zip(thresholds, betas, epsilons, kept_counts):
        print(f"threshold={t:.2f}  beta={b:.3f}  epsilon={e:.4f}  (kept {n} bits)")

    plt.figure(figsize=(6, 4))
    plt.plot(betas, epsilons, marker="o")
    plt.xlabel("beta (fraction of bits kept)")
    plt.ylabel("epsilon (error rate among kept bits)")
    plt.title("Confidence-threshold sweep: beta vs epsilon")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("beta_epsilon_curve.png", dpi=150)
    print("\nSaved plot: beta_epsilon_curve.png")

    print("\n=== (B) joint confidence / neighboring-bit error correlation ===")
    joint = joint_neighbor_correlation(results)
    for k, v in joint.items():
        print(f"{k}: {v}")

    print("\nInterpretation:")
    ratio = joint["ratio_measured_over_independent"]
    if ratio > 1.3:
        print(f"Measured P(both wrong) is {ratio:.2f}x higher than independence would predict.")
        print("-> Errors on neighboring bits are CORRELATED (they cluster).")
        print("-> A 'random scattered bit error' model (independent epsilon per bit)")
        print("   underestimates how bad things look locally; the report's error")
        print("   model should account for clustered errors, not just a flat rate.")
    else:
        print(f"Measured P(both wrong) is close to the independence prediction (ratio={ratio:.2f}).")
        print("-> Errors on neighboring bits are approximately INDEPENDENT in this")
        print("   simulation -- a flat per-bit epsilon is a reasonable model here.")
