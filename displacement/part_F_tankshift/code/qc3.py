"""Test of a pairwise lead swap (1-2, 3-4, ...) on the background frames, and whether frames can be put back in order by superposition. No estimator."""
import numpy as np, itertools, sys
sys.argv = [""]; import importlib.util, io, contextlib
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sp = importlib.util.spec_from_file_location("q", R / "code/qc2.py"); q = importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(q)
M, A, D = q.M, q.A, q.D; np.set_printoptions(precision=2, suppress=True, linewidth=200)
t = 2 * np.pi * np.arange(16) / 16
def disk(slot):
    "ideal frame when channel k sits in slot[k]"
    th = t[slot]; L = np.log(2 * np.abs(np.sin((th[:, None] - th) / 2)) + np.eye(16)); a = np.arange(16); b = (a + 1) % 16
    return -(L[np.ix_(a, a)] - L[np.ix_(a, b)] - L[np.ix_(b, a)] + L[np.ix_(b, b)])
K = np.array([[len({i, (i+1) % 16} & {j, (j+1) % 16}) == 0 for j in range(16)] for i in range(16)])
def mis(m, slot):
    d = disk(slot)[K]; x = m[K]; g = (d @ x) / (d @ d); return 100 * np.linalg.norm(x - g * d) / np.linalg.norm(x)
I = np.arange(16); SW = I ^ 1; SH = (((I + 1) % 16) ^ 1) - 1; SH %= 16
print("misfit to ideal disk %, order: as labelled | swap 1-2,3-4.. | swap 2-3,4-5..")
for n, m in (("22 Dec bg", M(D["01_bg_full"])), ("today norods", M(A["A_bg_N_norods"])), ("today N_r1", M(A["A_bg_N_r1"])), ("today N_end", M(A["A_bg_N_end"]))): print(f"  {n:14s}", [round(float(mis(m, s)), 1) for s in (I, SW, SH)])
b, best = M(A["A_bg_N_norods"]), None; s = SW.copy(); c = mis(b, s)
alt = [(i, j) for i, j in itertools.combinations(range(16), 2)]; vals = []
for i, j in alt: z = s.copy(); z[[i, j]] = z[[j, i]]; vals.append(mis(b, z))
print("best further exchange of two leads from the 1-2,3-4 order:", round(min(vals), 1), "against", round(c, 1))
# superposition: slot pair (p,p+1) = channel pair (inv[p], inv[p+1]) written as a path of neighbouring channel pairs
def path(u, v):
    w = np.zeros(16); n = (v - u) % 16
    if n <= 8:
        for k in range(n): w[(u + k) % 16] += 1
    else:
        for k in range(16 - n): w[(v + k) % 16] -= 1
    return w
inv = np.argsort(SW); W = np.stack([path(inv[p], inv[(p + 1) % 16]) for p in range(16)]); fix = lambda m: W @ m @ W.T
if __name__ == "__main__":
    ref = M(D["01_bg_full"]); lr = lambda x, y: 100 * np.sqrt(np.mean((np.log(np.abs(x[K] / y[K])))**2))
    for n in ("N_norods", "N_r1", "N_r2", "N_end"):
        f = fix(M(A["A_bg_" + n])); print(n, "reordered: misfit to disk %", round(mis(f, I), 1), "| against 22 Dec log RMS %", round(lr(f, ref), 1), "| sign errors", int((f[K] > 0).sum()), "| reciprocity median %", round(100 * np.median(np.abs(f - f.T)[K] / np.abs(f[K])), 2))
    e = M(D["14_bg_full_end"]); print("22 Dec bg: misfit", round(mis(ref, I), 1), "reciprocity", round(100 * np.median(np.abs(ref - ref.T)[K] / np.abs(ref[K])), 2), "start vs end", round(lr(ref, e), 1))
    f = fix(M(A["A_bg_N_norods"])); print(np.stack([np.roll(f[i], -i) for i in range(16)])[:4]); F = lambda n: fix(M(A[n])); 
    print("repeat log RMS % reordered", {k: round(lr(F(f"A_bg_{k}_r1"), F(f"A_bg_{k}_r2")), 2) for k in ("N", "E2", "E7", "E11", "E15", "E2_E11", "all4")}, "N_r2/N_end", round(lr(F("A_bg_N_r2"), F("A_bg_N_end")), 2), "norods/N_r1", round(lr(F("A_bg_N_norods"), F("A_bg_N_r1")), 2))
    print("mean |dlog| % of the channels holding each slot, top 3")
    for r in ("r1", "r2"):
        for s in ("E2", "E7", "E11", "E15"):
            d = np.where(K, 100 * np.abs(np.log(np.abs(F(f"A_bg_{s}_{r}") / F(f"A_bg_N_{r}")))), 0); p = d.sum(0) + d.sum(1); p = (p + np.roll(p, 1)) / 52; o = np.argsort(-p)[:3]; print("  ", s, r, {f"slot{i+1}": round(float(p[i]), 1) for i in o})
    d = np.where(K, np.log(np.abs(F("A_P3_N") / F("A_bg_N_r2"))), 0); p = -(d.sum(0)); print("P3_N object, drop of |V| per sense pair (slots)", {f"{i+1}-{(i+1)%16+1}": round(float(p[i]), 2) for i in np.argsort(-p)[:4]})
    d = np.where(K, np.log(np.abs(M(D["02_P3_full_a"]) / ref)), 0); p = -(d.sum(0)); print("22 Dec P3", {f"{i+1}-{(i+1)%16+1}": round(float(p[i]), 2) for i in np.argsort(-p)[:4]})
