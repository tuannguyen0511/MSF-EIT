"""X1 steps 1-3: Woodbury update vs 26 stored EIDORS operators and vs direct solves (all 136 fault sets)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.linalg as sl
from x1_common import B, load, fault_sets, update

_g = {}
def init():
    J, Q, P, lam = load()
    Re = np.linalg.solve(J.T @ J + lam**2 * Q, J.T)
    _g.update(J=J, L=lam**2 * Q, P=P, R=P @ Re, G=J @ Re)

def one(a):
    fid, S, F, A = a
    RS = update(_g["R"], _g["G"], F, A)
    JA = _g["J"][A]
    c = sl.cho_factor(JA.T @ JA + _g["L"], lower=True, overwrite_a=True, check_finite=False)
    D = _g["P"] @ sl.cho_solve(c, JA.T, check_finite=False)
    r = dict(fault_id=fid, electrodes_1based="+".join(str(e + 1) for e in S), n_lost=len(F), n_active=len(A),
             relerr_vs_direct=np.abs(RS - D).max() / np.abs(D).max(),
             cond_I_minus_GFF=np.linalg.cond(np.eye(len(F)) - _g["G"][np.ix_(F, F)]))
    p = B / f"gn/R_S/R_S_{fid:03d}.npz"
    if p.exists():
        z = np.load(p)
        assert np.array_equal(z["active_indices"].ravel(), A), f"ACTIVE_{fid}"
        assert [e for e in z["electrodes_0based"].ravel().tolist() if e >= 0] == list(S), f"ELEC_{fid}"
        r["relerr_vs_stored"] = np.abs(RS - z["R"]).max() / np.abs(z["R"]).max()
    return r

if __name__ == "__main__":
    fs = fault_sets()
    assert len(fs) == 137 and all(len(f[2]) == 52 for f in fs[1:17]), "SINGLES_52"
    assert len(next(f[2] for f in fs if f[1] == (0, 8))) == 96, "PAIR_1_9_96"
    print("CHECK singles lose 52, pair (1,9) loses 96: PASS")
    with ProcessPoolExecutor(4, initializer=init) as ex:
        d = pd.DataFrame(ex.map(one, fs[1:]))
    d.to_csv(B / "results/x1_errors_per_fault_set.csv", index=False)
    print("lost-channel counts (n sets):", d.n_lost.value_counts().sort_index().to_dict())
    s = pd.DataFrame([dict(comparison=n, n_sets=int(d[c].notna().sum()), max_relerr=d[c].max(), median_relerr=d[c].median())
                      for n, c in (("update vs stored EIDORS", "relerr_vs_stored"), ("update vs direct Cholesky solve", "relerr_vs_direct"))])
    s.to_csv(B / "results/x1_error_summary.csv", index=False)
    print(s.to_string(index=False)); print("max cond(I-G_FF)=%.3g" % d.cond_I_minus_GFF.max()); print("X1_ERRORS=DONE")
