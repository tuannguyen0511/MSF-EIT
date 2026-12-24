"""Which hardware electrode was moved or detached, and how today's background compares with 22 Dec. No estimator."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R.parent / "part_B_tank/data/MSF_thucnghiem_bosung"
def load(P):
    o = {}
    for js in sorted(P.glob("*.json")):
        q = pd.read_csv(P / ("_".join(js.stem.split("_")[:3]) + ".csv")); o[js.stem.split("_", 3)[3]] = q.groupby("idx")[["real_ohm", "imag_ohm", "Fp", "Fm", "Sp", "Sm", "touches_drive"]].mean()
    return o
A, D = load(R / "data/A"), load(O); np.set_printoptions(precision=2, suppress=True, linewidth=200)
M = lambda q: q.real_ohm.values.reshape(16, 16)
print("states 22 Dec", list(D))
def zero_el(q):
    z = np.abs(q.real_ohm.values) < 1e-3; r = q[z]; return z.sum(), {int(e) + 1: int(((r[["Sp", "Sm"]] == e).any(axis=1)).sum()) for e in range(16)}, {int(e) + 1: int(((r[["Fp", "Fm"]] == e).any(axis=1)).sum()) for e in range(16)}
for k, q in list(D.items()) + list(A.items()):
    if "det" in k: print(k, "\n  zero rows, by sense electrode (1-based), by drive electrode:", *zero_el(q), sep="\n   ")
n, d = M(A["A_bg_N_norods"]), M(D["01_bg_full"])
print("\nrows = drive pair, columns = sense pair offset from drive (0..15). today"); roll = lambda m: np.stack([np.roll(m[i], -i) for i in range(16)]); print(roll(n)); print("22 Dec"); print(roll(d))
print("\nmean pattern today", roll(n).mean(0)); print("mean pattern 22 Dec", roll(d).mean(0))
t = 2 * np.pi * np.arange(16) / 16; L = np.log(np.maximum(2 * np.abs(np.sin((t[:, None] - t) / 2)), 1e-9)); g = np.array([L[0, m] - L[0, (m+1) % 16] - L[1, m] + L[1, (m+1) % 16] for m in range(16)]); print("disk pattern (offsets 2..14, scaled)", (g / g[8])[2:15]); print("today /offset 8", (roll(n).mean(0) / roll(n).mean(0)[8])[2:15]); print("22 Dec/offset 8", (roll(d).mean(0) / roll(d).mean(0)[8])[2:15])
print("\nsingle moves, change (ohm) by sense pair for far drives; |dV| summed over kept drives, per sense pair (1-based a-b)")
keep = A["A_bg_N_r1"].touches_drive.values.reshape(16, 16) == 0
for r in ("r1", "r2"):
    for e in ("E2", "E7", "E11", "E15"):
        x = M(A[f"A_bg_{e}_{r}"]) - M(A[f"A_bg_N_{r}"]); x = np.where(keep, x, 0); s = np.abs(x).sum(0); print(e, r, "sense", {f"{i+1}-{(i+1)%16+1}": round(float(s[i]), 2) for i in np.argsort(-s)[:4]}, "drive", {f"{i+1}-{(i+1)%16+1}": round(float(v), 2) for v, i in sorted(((np.abs(x).sum(1)[i], i) for i in range(16)), reverse=True)[:4]})
print("\nlargest N_r1 to N_r2 changes"); x = np.log(np.abs(M(A["A_bg_N_r2"]) / M(A["A_bg_N_r1"]))); x = np.where(keep, x, 0)
for i in np.argsort(-np.abs(x).ravel())[:10]: a, b = divmod(i, 16); print(f"  drive {a+1}-{(a+1)%16+1} sense {b+1}-{(b+1)%16+1}", {k: round(float(M(A['A_bg_'+k])[a, b]), 3) for k in ("N_norods", "N_r1", "N_r2", "N_end")})
f = lambda a, b: 100 * np.linalg.norm(np.where(keep, M(A[a]) - M(A[b]), 0)) / np.linalg.norm(np.where(keep, M(A[b]), 0)); B = "A_bg_"
print("\nrelative norm change %", {f"{a}/{b}": round(float(f(B + a, B + b)), 2) for a, b in (("N_norods", "N_r1"), ("N_r2", "N_r1"), ("N_end", "N_r2"), ("E2_r1", "N_r1"), ("E7_r1", "N_r1"), ("E11_r1", "N_r1"), ("E15_r1", "N_r1"), ("E2_r2", "E2_r1"), ("E7_r2", "E7_r1"), ("E11_r2", "E11_r1"), ("E15_r2", "E15_r1"), ("all4_r2", "all4_r1"), ("E2_single", "E2_r2"), ("E7_single", "E7_r2"))})
