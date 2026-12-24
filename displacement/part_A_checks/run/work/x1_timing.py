"""X1 steps 4-5: single-thread timings (median of 50) and memory. Run alone on an idle machine.
Direct solve and precomputation use Cholesky (LAPACK potrf/potrs); P is applied as a sparse matrix if <10% dense."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import time
import numpy as np, pandas as pd, scipy.linalg as sl, scipy.sparse as sp
from x1_common import B, load, fault_sets, update
try:
    from threadpoolctl import threadpool_info
    print("BLAS:", [(i["internal_api"], i.get("version"), i["num_threads"]) for i in threadpool_info()])
except ImportError:
    print("threadpoolctl not installed; thread count set by environment = 1")
np.show_config()
N = 50
J, Q, P, lam = load(); L = lam**2 * Q
dens = np.count_nonzero(P) / P.size
Pop = sp.csr_matrix(P) if dens < .1 else P
print(f"P density={dens:.4f} sparse={dens < .1}")

def solve(JA):
    c = sl.cho_factor(JA.T @ JA + L, lower=True, overwrite_a=True, check_finite=False)
    return sl.cho_solve(c, JA.T, check_finite=False)

def timeit(fn, n=N):
    t = []
    for _ in range(n):
        a = time.perf_counter(); fn(); t.append(1e3 * (time.perf_counter() - a))
    return np.median(t), np.percentile(t, 25), np.percentile(t, 75)

def pre():
    Re = solve(J); return Pop @ Re, J @ Re

R, G = pre(); fs = fault_sets(); rows = []; per = []
for i, S, F, A in fs[1:]:
    update(R, G, F, A)
    m = timeit(lambda: update(R, G, F, A)); per.append(dict(fault_id=i, n_lost=len(F), median_ms=m[0], q25_ms=m[1], q75_ms=m[2]))
per = pd.DataFrame(per); per.to_csv(B / "results/x1_update_time_per_fault_set.csv", index=False)
for n, g in per.groupby("n_lost"):
    rows.append(dict(item="update", n_lost=n, n_sets=len(g), reps=N, median_ms=g.median_ms.median(), min_set_ms=g.median_ms.min(), max_set_ms=g.median_ms.max()))
print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
byid = {f[1]: f for f in fs}
for name, S in (("direct solve, single (E1)", (0,)), ("direct solve, pair (E1,E9)", (0, 8))):
    F, A = byid[S][2:]; JA = J[A]
    m = timeit(lambda: Pop @ solve(JA)); rows.append(dict(item=name, n_lost=len(F), n_sets=1, reps=N, median_ms=m[0], q25_ms=m[1], q75_ms=m[2])); print(rows[-1], flush=True)
m = timeit(pre); rows.append(dict(item="precompute R and G (once)", n_lost=0, n_sets=1, reps=N, median_ms=m[0], q25_ms=m[1], q75_ms=m[2])); print(rows[-1])
pd.DataFrame(rows).to_csv(B / "results/x1_timing.csv", index=False)
mem = []
for name, shape in (("R", R.shape), ("G", G.shape), ("R_S single (52 lost)", (R.shape[0], 156)), ("R_S pair (1,9) (96 lost)", (R.shape[0], 112))):
    k = int(np.prod(shape)); mem.append(dict(array=name, shape="x".join(map(str, shape)), bytes_float64=8 * k, bytes_float32=4 * k))
mem = pd.DataFrame(mem); mem.to_csv(B / "results/x1_memory.csv", index=False); print(mem.to_string(index=False)); print("X1_TIMING=DONE")
