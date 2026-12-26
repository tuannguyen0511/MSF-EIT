"""Relative reciprocity error of the tank background frames (part F) and of the 1 kHz frames of the limb phantoms: norm of the differences within pairs over the norm of the voltages."""
import sys; from pathlib import Path
K = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(K / "code"), str(K.parent / "part_E_selfcal/code")]
from load_k import *
V = load(); rk = {(a, b): i for i, (a, b) in enumerate(zip(di, mj))}; pr = np.array([(i, rk[b, a]) for (a, b), i in rk.items() if a < b]); rec = lambda v: np.linalg.norm(np.abs(v[pr[:, 0]]) - np.abs(v[pr[:, 1]])) / np.linalg.norm(v)
sdl = lambda v: np.sqrt(np.mean(np.log(np.abs(v[pr[:, 0]] / v[pr[:, 1]]))**2) / 2)
for b in (3, 5, 7, 9): print("phantom", b, "reciprocity error %.3f, SD of a log reading %.3f" % (rec(V[b][0]), sdl(V[b][0])))
P = K.parent / "part_F_tankshift/code/analyse_f.py"; src = P.read_text(encoding="utf8"); a = src.index("rng = np.random.default_rng(20261224)"); __file__ = str(P); exec(compile(src[:a], "analyse_f", "exec"))
k = [s for s in st if "_bg_" in s and "det13" not in s]; r = [rec(np.asarray(st[s]).ravel()) for s in k]; q = [sdl(np.asarray(st[s]).ravel()) for s in k]; print("tank", len(k), "frames, reciprocity error %.4f to %.4f, SD of a log reading %.4f to %.4f" % (min(r), max(r), min(q), max(q)))
