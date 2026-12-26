"""Post hoc, after run_k.py: angle error that an instrument error of the observed non-reciprocal size would cause, and agreement between estimators."""
import sys; from pathlib import Path
K = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(K / "code"), str(K.parent / "part_E_selfcal/code")]
from load_k import *; from base import *; import pandas as pd
F = Fast(); E = Est(F, 1e-3, .4); T = lambda x: F.o.T(np.atleast_2d(x), F64); V = load(); r = np.random.default_rng(20261902); rk = {(a, b): i for i, (a, b) in enumerate(zip(di, mj))}; ex = np.array([rk[b, a] for a, b in zip(di, mj)]); A = np.load(K / "results/estimates.npz"); O = []
for b in (3, 5, 7, 9):
    v = V[b][0]; sd = np.abs(np.log(v / v[ex])) / np.sqrt(2); X = v * np.exp(r.normal(size=(2000, 208)) * sd)   # independent error of every reading, SD from its own reciprocal pair
    X5 = v * np.exp(r.normal(size=(2000, 208)) * np.sqrt((sd**2).mean()))
    for e, f in (("ridge", lambda x: E.ridge(0, T(x))), ("model", lambda x: E.model(0, T(x)))): a = f(v).cpu().numpy(); O.append(dict(bsa=b, est=e, rms_estimate=rms(a), instrument_error=rms(f(X).cpu().numpy() - a), instrument_error_equal_sd=rms(f(X5).cpu().numpy() - a), sd_log=np.sqrt((sd**2).mean())))
    print(b, "correlation ridge-model", round(np.corrcoef(A[f"ridge_{b}"][0], A[f"model_{b}"][0])[0, 1], 2), "ridge-joint", round(np.corrcoef(A[f"ridge_{b}"][0], A[f"joint_{b}"][0])[0, 1], 2))
O = pd.DataFrame(O); O.to_csv(K / "results/instrument_error.csv", index=False); print(O.round(2).to_string())
