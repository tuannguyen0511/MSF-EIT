"""QC: size of the change of each single move against the change an ideal disk gives for 0..3 spacers. Forward model only, no estimator."""
import io, contextlib, importlib.util, sys, numpy as np
from pathlib import Path
P, B = sys.argv[1:3]
sp = importlib.util.spec_from_file_location("q3", Path(__file__).with_name("qc3.py")); z = importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(z)
A = z.q.load(Path(P)); K = z.K; M = lambda k: z.M(A[k])
def disk(d):
    th = z.t + np.deg2rad(d); L = np.log(2 * np.abs(np.sin((th[:, None] - th) / 2)) + np.eye(16)); a = np.arange(16); b = (a + 1) % 16
    return L[np.ix_(a, a)] - L[np.ix_(a, b)] - L[np.ix_(b, a)] + L[np.ix_(b, b)]
R = lambda x, y: 100 * np.sqrt(np.mean(np.log(np.abs(x[K] / y[K]))**2))
for n, c in ((1, 5), (2, 8)): d = np.zeros(16); d[4] = 2 * np.degrees(np.arcsin(c / 160)); print(f"ideal, {n} spacers ({d[4]:.1f} deg): RMS dlog % {R(disk(d), disk(np.zeros(16))):.1f}")
for e in ("E2", "E7", "E11", "E15"): print(e, {r: round(float(R(M(f"{B}_bg_{e}_{r}"), M(f"{B}_bg_N_{r}"))), 1) for r in ("r1", "r2")})
