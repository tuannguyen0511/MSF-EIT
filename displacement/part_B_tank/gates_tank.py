"""Gate: the standalone runtime must reproduce the registered models on lymph phantom frames.
Run: python gates_tank.py   (from part_B_tank). Prints ALL_GATES=PASS or stops.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "runtime"))
from msf_runtime import Runtime, SETS  # noqa: E402

fx = np.load(H / "parity" / "parity_fixture.npz")
rt = Runtime(H / "checkpoints")
worst = {}
for i in range(len(fx["ks"])):
    S = SETS[int(fx["ks"][i])]
    for name, key in (("GN", "B0"), ("B2-FA", "B2-FA"), ("MSF-FA", "MSF-FA")):
        im, s, g = rt.predict(name, 42, fx["raw"][i], fx["ref"][i], S)
        ref_im = fx[f"img_{key}"][i]
        e = np.abs(im - ref_im).max() / max(np.abs(ref_im).max(), 1e-12)
        ge = abs(g - fx[f"gain_{key}"][i]) / fx[f"gain_{key}"][i]
        worst[name] = max(worst.get(name, 0), e, ge)
for name, e in worst.items():
    ok = e < 1e-4
    print(f"GATE_PARITY_{name}={'PASS' if ok else 'FAIL'} worst_rel_err={e:.2e}")
    if not ok:
        raise SystemExit("STOP_PARITY_" + name)
print("ALL_GATES=PASS")
