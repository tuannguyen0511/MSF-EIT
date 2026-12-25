"""Angles of equally spaced electrodes on an ellipse after the conformal map of the ellipse onto the disk (centre fixed). For a homogeneous
isotropic body these are the angles at which a disk gives the same voltages. f(z) = z exp(h + i h*), with h harmonic and h = -log|z| on the boundary."""
import numpy as np
def shift(q, phi, theta):
    """theta: normalised arc length of the electrodes (rad), axis direction phi. Returns conformal angle minus theta, in degrees."""
    if q == 1: return 0 * theta
    a = np.sqrt(q); t = np.linspace(0, 2 * np.pi, 4001); z = a * np.cos(t) + 1j * np.sin(t) / a; f = np.hypot(a * np.sin(t), np.cos(t) / a); c = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))]; c *= 2 * np.pi / c[-1]
    P = np.stack([z**(2 * k) for k in range(14)], 1); k = np.linalg.lstsq(P.real, -np.log(np.abs(z)), rcond=None)[0]; assert np.abs(P.real @ k + np.log(np.abs(z))).max() < 1e-6
    u = np.interp(np.mod(theta - phi, 2 * np.pi), c, t); w = a * np.cos(u) + 1j * np.sin(u) / a; an = np.angle(w * np.exp(np.stack([w**(2 * j) for j in range(14)], 1) @ k)); return np.rad2deg(np.angle(np.exp(1j * (an - (theta - phi)))))
def reference(q, phi, disk):
    """Equivalent angles minus nominal ones (deg), from stored disk angles. disk: shift of the electrodes in disk coordinates (deg)."""
    import gen_h as g
    if q == 1: return disk
    a = np.sqrt(q); t = np.linspace(0, 2 * np.pi, 4001); f = np.hypot(a * np.sin(t), np.cos(t) / a); c = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))]; c *= 2 * np.pi / c[-1]
    s = np.interp(np.mod(g.TH + np.deg2rad(disk) - phi, 2 * np.pi), t, c) + phi; return shift(q, phi, s) + np.rad2deg(np.angle(np.exp(1j * (s - g.TH))))
if __name__ == "__main__":
    import gen_h as g, sys; from pathlib import Path; sys.path.insert(0, str(g.H.parent / "part_E_selfcal/code")); import torch; from base import disk_log
    inj, ms = (torch.tensor(g.gen.pr[k].astype(int)) for k in ("inj", "meas")); n = np.full(16, g.W0); z0 = np.full(16, g.gen.z0); s1 = np.ones(len(g.E)); L = lambda th: disk_log(torch.tensor(th)[None], inj, ms)[0].numpy(); v0 = np.log(np.abs(g.Geom(1., 0).solve(s1, g.gen.electrodes(g.TH, n), z0))); cen = lambda x: x - np.median(x)
    for q in (1.1, 1.2, 1.3):
        G = g.Geom(q, .4); m = cen(np.log(np.abs(G.solve(s1, G.electrodes(g.TH, n), z0))) - v0); aff = np.rad2deg(g.wrap(G.inv(g.TH) - g.TH)); con = shift(q, .4, g.TH); p = lambda d: cen(L(g.TH + np.deg2rad(d)) - L(g.TH)); print(q, "RMS affine %.2f conformal %.2f deg, corr %.3f" % (np.sqrt((aff**2).mean()), np.sqrt((con**2).mean()), np.corrcoef(aff, con)[0, 1]), "| log-voltage change of the ellipse left unexplained: nominal %.3f affine %.3f conformal %.3f" % tuple(np.sqrt(((m - x)**2).mean()) for x in (0 * m, p(aff), p(con))))
