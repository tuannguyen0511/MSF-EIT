"""Lymph phantom scorer with a decoy at any rotation angle (for empirical nulls).

geometry_at(mask, theta_deg) reproduces metrics.build_geometry exactly when theta_deg = 45
(the registered decoy), and places the decoy ROI at any other angle otherwise. Rotation is
counter-clockwise in the image (x right, y up). The true cavities and the bone stay excluded
from every decoy ROI, as in the registered metric.

score(image, geom, cavity, decoy) returns metrics.evaluate_roi(...) for the target (decoy=False)
or for the rotated decoy (decoy=True).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as m  # noqa: E402


def geometry_at(mask: np.ndarray, theta_deg: float) -> "m.Geometry":
    N, STEP = m.N, m.STEP
    x1 = (np.arange(N) - (N - 1) / 2) * STEP
    y1 = ((N - 1) / 2 - np.arange(N)) * STEP
    x, y = np.meshgrid(x1, y1)
    disk = x * x + y * y <= 1.0
    real_gt = (mask >= 1) & (mask <= 4)
    excl = real_gt | (mask == 5)
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    out = {}
    for cav in range(1, 5):
        gt = mask == cav
        center = (float(x[gt].mean()), float(y[gt].mean()))
        req = math.sqrt(int(gt.sum()) * STEP * STEP / math.pi)
        rroi = 1.5 * req
        roi = disk & ((x - center[0]) ** 2 + (y - center[1]) ** 2 <= rroi ** 2)
        bg = roi & ~excl
        valid = roi & (mask != 5)
        dc = (c * center[0] - s * center[1], s * center[0] + c * center[1])
        droi = disk & ((x - dc[0]) ** 2 + (y - dc[1]) ** 2 <= rroi ** 2)
        xinv, yinv = c * x + s * y, -s * x + c * y
        pgt = m.shifted_mask_nn(gt, xinv, yinv)
        dvalid = droi & ~excl
        out[cav] = dict(center=center, r_eq=req, roi_radius=rroi, gt=gt, roi=roi, bg=bg, valid=valid,
                        decoy_center=dc, decoy_roi=droi, decoy_gt=pgt, decoy_bg=dvalid & ~pgt,
                        decoy_valid=dvalid, decoy_target=dvalid & pgt)
    return m.Geometry(mask=mask, disk=disk, x=x, y=y, target=out)


def usable(geom, cav: int) -> bool:
    """A decoy ROI is usable when it has >= 2 background pixels and >= 1 target pixel."""
    d = geom.target[cav]
    return int(d["decoy_bg"].sum()) >= 2 and int(d["decoy_target"].sum()) >= 1


def score(image: np.ndarray, geom, cav: int, decoy: bool) -> dict:
    im = np.asarray(image, float).copy()
    im[~geom.disk] = np.nan
    return m.evaluate_roi(im, geom, cav, decoy=decoy)
