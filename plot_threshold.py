"""Clean sweep + plot: recovery success vs beta, scattered vs clustered, at
matched epsilon. Saves threshold_scattered_vs_clustered.png and prints data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from branch_prune import success_rate

K = 64
EPS = 0.10
TRIALS = 80
BEAM = 128
betas = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

sc, cl = [], []
print(f"RSA {K}-bit primes, beam {BEAM}, {TRIALS} trials/cell, epsilon={EPS}")
print(f"{'beta':>6} | {'scattered':>10} | {'clustered':>10}")
for b in betas:
    s, _ = success_rate(K, b, EPS, "scattered", n_trials=TRIALS, beam_width=BEAM)
    c, _ = success_rate(K, b, EPS, "clustered", n_trials=TRIALS, beam_width=BEAM, mean_burst=6)
    sc.append(s * 100)
    cl.append(c * 100)
    print(f"{b:>6.2f} | {s*100:>9.0f}% | {c*100:>9.0f}%")

plt.figure(figsize=(7, 4.5))
plt.plot(betas, sc, marker="o", label="scattered errors (independent per bit)")
plt.plot(betas, cl, marker="s", label="clustered errors (bursts, mean len 6)")
plt.xlabel("beta  (fraction of bits known)")
plt.ylabel("key-recovery success rate (%)")
plt.title(f"Branch-and-prune recovery vs error structure\n(matched epsilon={EPS} among known bits)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(-3, 103)
plt.tight_layout()
plt.savefig("threshold_scattered_vs_clustered.png", dpi=150)
print("\nSaved: threshold_scattered_vs_clustered.png")
