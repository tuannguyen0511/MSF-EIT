"""ridge-fat: the ridge estimator of part E, with the frames of the cases that have a layer replaced (same scenes, displacements, noise)."""
import sys, json
from pathlib import Path
J = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(J / "code"), str(J.parent / "part_H_checks/code"), str(J.parent / "part_E_selfcal/code")]
from base import *
class EstFat(Est):
    def __init__(s, F, lam, sig, fat=True, err=.02, seed=20261400):
        s.F = F; fs = sorted(DD.glob("train_*.npz")); V, d = [], []
        for f in fs: z = np.load(f); V.append(z["V"][:, 0, 0]); d.append(z["disp"][:, 0])
        V, d = np.concatenate(V), np.concatenate(d); s.n_fat = 0
        if fat:
            for f in sorted((J / "data").glob("train_*.npz")): z = np.load(f); assert np.abs(d[z["idx"]] - z["disp"]).max() < 1e-9; V[z["idx"]] = z["V"]; s.n_fat += len(z["idx"])
        s.Y = torch.tensor(d, device="cuda"); r = np.random.default_rng(seed); snr = r.uniform(40, 70, (len(V), 1)); V = (V + r.normal(size=V.shape) * np.sqrt((V**2).mean(1, keepdims=True)) * 10**(-snr / 20)) * (1 + err * r.normal(size=V.shape))
        s.X = torch.tensor(np.log(np.abs(V) + 1e-12), device="cuda"); s.lam, s.sig, s.c = lam, sig, {}
def noise1(a, i, seed, snr=50): r = np.random.default_rng([seed, i]); return a + r.normal(0, np.sqrt((a * a).mean()) * 10**(-snr / 20), 208)
