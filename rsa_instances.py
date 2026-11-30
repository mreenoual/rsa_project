"""Toy RSA instances for Qrisp's Shor-based decryption. One subprocess per instance."""
import argparse, math, re, subprocess, sys, time

# (p, q, e)
INSTANCES = [(3,5,3), (3,7,5), (3,11,7), (5,7,5), (5,11,3), (5,13,7),
             (7,11,7), (11,13,7), (17,19,5), (29,31,11)]
MSG = 2

CHILD = """
from qrisp.shor import rsa_encrypt, rsa_decrypt
c = rsa_encrypt({e}, {N}, {m})
print('RESULT', c, rsa_decrypt({e}, {N}, c))
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=120, help="seconds per instance")
    args = ap.parse_args()
    print(f"{'N':>5} {'p x q':>8} {'e':>3} {'bits':>4} {'qubits':>6} {'time_s':>7}  status", flush=True)
    for p, q, e in INSTANCES:
        N = p * q
        assert math.gcd(e, (p-1)*(q-1)) == 1
        t = time.time()
        try:
            r = subprocess.run([sys.executable, "-c", CHILD.format(e=e, N=N, m=MSG)],
                               capture_output=True, text=True, timeout=args.timeout)
            out, err = r.stdout, r.stderr
            m = re.search(r"RESULT (\d+) (\d+)", out)
            status = ("ok" if int(m[2]) == MSG else "WRONG") if m else \
                     "error: " + (err.strip().splitlines() or [f"exit {r.returncode}"])[-1][:80]
        except subprocess.TimeoutExpired as ex:
            out, err = ex.stdout or "", ex.stderr or ""
            status = "timeout"
        text = "".join(x.decode(errors="ignore") if isinstance(x, bytes) else x for x in (out, err))
        qb = re.findall(r"Simulating (\d+) qubits", text)
        print(f"{N:>5} {f'{p}x{q}':>8} {e:>3} {N.bit_length():>4} {qb[-1] if qb else '?':>6} "
              f"{time.time()-t:>7.1f}  {status}", flush=True)

if __name__ == "__main__":
    main()
