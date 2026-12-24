"""Port of local_clearance_ok (gen_F2_sample.m): distance between two closed polygons, 0 if they cross or contain each other."""
import numpy as np
from matplotlib.path import Path as MP
area = lambda v: .5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1)))
def contains(v, px, py): return MP(np.vstack([v, v[:1]])).contains_points(np.c_[np.ravel(px), np.ravel(py)]).reshape(np.shape(px))
def _pd(a, b):
    b1 = np.roll(b, -1, 0); d = b1 - b; t = np.clip(((a[:, None] - b) * d).sum(2) / (d**2).sum(1), 0, 1); return np.sqrt(((a[:, None] - b - t[..., None] * d)**2).sum(2).min())
def dist(a, b):
    if contains(b, *a.T).any() or contains(a, *b.T).any(): return 0.
    da, db = np.roll(a, -1, 0) - a, np.roll(b, -1, 0) - b; cr = lambda u, w: u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]
    c1, c2 = cr(da[:, None], b[None] - a[:, None]), cr(da[:, None], np.roll(b, -1, 0)[None] - a[:, None]); d1, d2 = cr(db[None], a[:, None] - b[None]), cr(db[None], np.roll(a, -1, 0)[:, None] - b[None])
    if ((c1 * c2 <= 0) & (d1 * d2 <= 0)).any(): return 0.
    return min(_pd(a, b), _pd(b, a))
