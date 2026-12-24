"""Direction convention, without tank data: electrode angles in the code, and a simulated E2 moved toward E3 given to the locked estimators."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part_E_selfcal/code"))
from base import *
F = Fast(); o = F.o; print("th0 deg E1..E16:", np.rad2deg(F.th0.cpu().numpy()).round(1).tolist())
th = F.th0.clone(); s = float(torch.sign(torch.atan2((F.th0[2] - F.th0[1]).sin(), (F.th0[2] - F.th0[1]).cos()))); print("sign of the angle step E2 to E3:", s)
th[1] = F.th0[1] + s * np.deg2rad(3.6); V = disk_log(th[None], F.inj, F.meas).exp(); V0 = disk_log(F.th0[None], F.inj, F.meas).exp(); est = Est(F, 1e-3, .4)
for g in ("ridge", "model"): print(g, "estimate at E2 for a simulated move of 3.6 deg toward E3:", round(float((getattr(est, g)(0, V) - getattr(est, g)(0, V0))[0, 1]), 2))
