"""Constants of the joint estimator on part D validation data (no test data), as for the other two estimators in part E."""
import json, joint; from base_paths import *; from joint import *
from base import *; from msf_runtime import SETS
F = Fast(); o = F.o; J = joint.Joint(o.th0, o.rt.inj, o.rt.meas); f = sorted((ROOT / "part_D_geometry/data").glob("val_*.npz"))[0]; z = np.load(f); V, d = z["V"][:400, 0], z["disp"][:400, 0]; ref = o.T(np.array([noisy(V[i, 0], V[i, 1], 20261306, i)[1] for i in range(400)]), F64); est = Est(F, 1e-3, .4); R = []; t = time.time(); KS = (0, 5, 13)
er = lambda p, k: rms((p.cpu().numpy() - d)[:, np.setdiff1d(np.arange(16), list(SETS[k]))]); print("none ", [round(er(0 * ref[:, :16], k), 3) for k in KS]); print("ridge", [round(er(est.ridge(k, ref), k), 3) for k in KS]); print("model", [round(er(est.model(k, ref), k), 3) for k in KS], flush=True)
# a first grid (sn 0.01 to 0.1, sq 0.25 to 2) had its best value at the edge sq = 0.25, so smaller values were added
for sn in (.02, .035, .05):
    for sq in (.08, .15, .25):
        e = [er(torch.cat([J(x, o.bad[k].expand(len(x), 208), sn, sq) for x in ref.split(200)]), k) for k in KS]; R.append((np.mean(e), sn, sq)); print(sn, sq, np.round(e, 3), round(time.time() - t), "s", flush=True)
b = min(R); (H / "joint_constants.json").write_text(json.dumps(dict(sn=b[1], sq=b[2], val_error=b[0]))); print("BEST", b)
