"""
Quantum analog of the ML/RL side-information study: how does Shor's cost fall
as side information supplies bits of the secret the quantum step must find?

Mechanism (from Qrisp's own order-finding): the phase-estimation register has
2n+1 counting qubits, and EACH counting qubit drives one controlled modular
multiplication -- the dominant cost. Side information that fixes j of those
bits means j fewer counting qubits => j fewer controlled modular mults =>
fewer qubits, gates, and depth. So register size is the lever, and
beta = j/(2n+1) is the fraction of the register supplied by side information
(the quantum counterpart of the classical known-bit fraction beta).

This script measures, on the REAL compiled Qrisp circuits:
  (A) cost vs register truncation  -> qubits, CX, Toffoli(CCX), depth  (compile only, fast)
  (B) success vs truncation        -> does it still recover a factor   (full simulation, small N)

Honest scope: (B) truncates NAIVELY (just fewer QPE bits = lower precision),
which shows the precision floor you hit WITHOUT side information. True
Ekera-Hastad known-bit truncation supplies those bits so success is retained
at the reduced size -- implementing that faithfully is the next step; here we
quantify the per-bit cost saving (A) and the naive precision floor (B).
"""
import math
from qrisp import QuantumFloat, QFT, control, h
from qrisp.shor import QuantumModulus
from qrisp.algorithms.shor.shors_algorithm import _find_optimal_a, _extract_order

INSTANCES = [(3, 5, 3), (3, 7, 5), (3, 11, 7), (5, 7, 5), (5, 11, 3),
             (5, 13, 7), (7, 11, 7), (11, 13, 7), (17, 19, 5), (29, 31, 11)]


def build(a, N, t):
    """Order-finding circuit for base a mod N with t counting qubits."""
    qg = QuantumModulus(N)
    qg[:] = 1
    qpe = QuantumFloat(t, exponent=-t)
    h(qpe)
    aa = a
    for qb in qpe:
        with control(qb):
            qg *= aa
            aa = (aa * aa) % N
    QFT(qpe, inv=True)
    return qg, qpe


def cost_of(a, N, t):
    qg, qpe = build(a, N, t)
    qc = qg.qs.compile()
    ops = qc.count_ops()
    cx = ops.get("cx", 0)
    ccx = ops.get("ccx", 0)
    return {
        "qubits": qc.num_qubits(),
        "cx": cx,
        "ccx": ccx,
        "two_plus": cx + ccx,
        "depth": qc.depth(),
    }


def success_of(a, N, t, shots=1):
    """Run the truncated circuit, extract an order, check it yields a factor."""
    for _ in range(shots):
        qg, qpe = build(a, N, t)
        mes = qpe.get_measurement()
        try:
            r = _extract_order(mes, a, N)
        except Exception:
            r = None
        if r and r % 2 == 0:
            g = math.gcd(pow(a, r // 2, N) + 1, N)
            if g not in (1, N):
                return True
    return False


if __name__ == "__main__":
    print("=== (A) COST vs register truncation (real compiled circuits) ===")
    print(f"{'N':>5} {'n':>2} {'full_t':>6} {'t':>3} {'j':>2} {'beta':>5} "
          f"{'qubits':>6} {'CX':>6} {'CCX':>5} {'depth':>6}")
    costA = {}
    for p, q, e in INSTANCES:
        N = p * q
        n = math.ceil(math.log2(N))
        a = _find_optimal_a(N)[0]
        full = 2 * n + 1
        # coarse set of truncation points: full, and drops of 1,2,4,...,n
        tset = sorted({full, full - 1, full - 2, full - 4, full - (n // 2 or 1),
                       full - n}, reverse=True)
        tset = [t for t in tset if t >= 2]
        rows = []
        for t in tset:
            c = cost_of(a, N, t)
            j = full - t
            beta = j / full
            rows.append((t, j, beta, c))
            print(f"{N:>5} {n:>2} {full:>6} {t:>3} {j:>2} {beta:>5.2f} "
                  f"{c['qubits']:>6} {c['cx']:>6} {c['ccx']:>5} {c['depth']:>6}",
                  flush=True)
        costA[N] = rows
        print()

    # per-bit saving: slope of two-qubit-gate count vs dropped bits j
    print("=== per-bit cost saving (CX+CCX dropped per bit of side info) ===")
    for N, rows in costA.items():
        full_cost = rows[0][3]["two_plus"]
        # average reduction per dropped bit across the sweep
        saves = []
        for (t, j, beta, c) in rows[1:]:
            if j > 0:
                saves.append((full_cost - c["two_plus"]) / j)
        if saves:
            print(f"  N={N:>4}: full 2-qubit gates={full_cost:>5}, "
                  f"~{sum(saves)/len(saves):>5.1f} gates saved per known bit")
