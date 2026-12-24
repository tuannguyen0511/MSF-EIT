"""Batch-1 CPU time per new electrode geometry and per frame (8 threads)."""
import json, time
from ops import *
torch.use_deterministic_algorithms(False); o = Ops("cpu"); torch.set_num_threads(8); M, B = o.net("MSF-FA", 42), o.net("B2-FA", 42); rg = np.random.default_rng(1); r = {}; N = 3 if TINY else 30
def med(name, f):
    f(); q = []
    for _ in range(N): t = time.perf_counter(); f(); q.append(1e3 * (time.perf_counter() - t))
    r[name] = [float(np.median(q)), *map(float, np.percentile(q, [25, 75]))]
c, b = o.cal(o.T(rg.normal(size=(1, 208)), torch.float64), o.T(np.ones((1, 208)), torch.float64), o.T([1], torch.long)); th = o.th0 + np.deg2rad(rg.uniform(-7, 7, 16)); R, G = o.Rnew(th); R = R.float(); tr = o.T(o.trig(th)[None])
with torch.inference_mode(): med("MSF-geo: new geometry", lambda: o.trig(th)); med("MSF-geo: one frame", lambda: o.forward("MSF", M, c, b, tr)); med("B2-geo: new geometry (Jacobian + operator)", lambda: o.Rnew(th)); med("B2-geo: one frame", lambda: o.forward("B2", B, c, b, None, R, G))
(RES / "timing_ms_median_q1_q3.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1)); print("TIMING=DONE")
