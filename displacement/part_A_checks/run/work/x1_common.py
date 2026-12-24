import itertools
from pathlib import Path
import numpy as np
B = Path(__file__).resolve().parent.parent

def load():
    f = np.load(B.parents[1] / "part_B_tank/runtime/frozen/gn_factors.npz")
    return f["J"], f["RtR"], f["P"], float(f["lambda"])

def fault_sets():
    p = np.load(B / "gn/protocol_adj208.npz")
    ch = np.hstack([p["inj"].reshape(208, 2), p["meas"].reshape(208, 2)]).astype(int)
    S = [()] + [(e,) for e in range(16)] + list(itertools.combinations(range(16), 2))
    out = []
    for i, s in enumerate(S):
        bad = np.isin(ch, s).any(1)
        out.append((i, s, np.flatnonzero(bad), np.flatnonzero(~bad)))
    return out

def update(R, G, F, A):
    return R[:, A] + R[:, F] @ np.linalg.solve(np.eye(len(F)) - G[np.ix_(F, F)], G[np.ix_(F, A)])
