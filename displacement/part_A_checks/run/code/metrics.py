"""Registered lymph-phantom ROI metric, copied verbatim from msf/metrics.py (MSF-EIT).
Functions: Geometry, shifted_mask_nn, component_at_peak, evaluate_roi. Do not edit."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.ndimage import label as connected_label

N = 64
R_MM = 45.0
STEP = 2.0 / N
STRUCT8 = np.ones((3, 3), dtype=np.uint8)

@dataclass(frozen=True)
class Geometry:
    mask: np.ndarray
    disk: np.ndarray
    x: np.ndarray
    y: np.ndarray
    target: dict[int, dict[str, Any]]

def shifted_mask_nn(mask: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    """Sample the 64x64 top-row-high Cartesian grid by nearest neighbor."""
    col = np.floor((xq / STEP + (N - 1) / 2) + .5).astype(int)
    row = np.floor(((N - 1) / 2 - yq / STEP) + .5).astype(int)
    inbounds = (row >= 0) & (row < N) & (col >= 0) & (col < N)
    result = np.zeros((N, N), dtype=bool)
    result[inbounds] = mask[row[inbounds], col[inbounds]]
    return result

def component_at_peak(response: np.ndarray, roi_valid: np.ndarray,
                      peak_idx: tuple[int, int], peak_abs: float) -> np.ndarray:
    """8-connected, peak-seeded, sign-consistent >=50% local peak mask."""
    if not np.isfinite(peak_abs) or peak_abs <= 0:
        return np.zeros(response.shape, bool)
    selected = roi_valid & np.isfinite(response) & (response >= .5 * peak_abs)
    components, _ = connected_label(selected, structure=STRUCT8)
    seed_id = int(components[peak_idx])
    if seed_id == 0:
        raise AssertionError("PEAK_NOT_INSIDE_HALF_MAX_COMPONENT")
    return components == seed_id

def evaluate_roi(image: np.ndarray, geometry: Geometry, cavity: int,
                 decoy: bool = False) -> dict[str, float | bool | int]:
    d = geometry.target[cavity]
    if decoy:
        center = d["decoy_center"]
        roi_valid = d["decoy_valid"]
        background = d["decoy_bg"]
        target = d["decoy_target"]
        truth = d["decoy_gt"]
    else:
        center = d["center"]
        roi_valid = d["valid"]
        background = d["bg"]
        target = d["gt"]
        truth = d["gt"]
    use_bg = background & np.isfinite(image)
    use_roi = roi_valid & np.isfinite(image)
    use_target = target & np.isfinite(image)
    if np.count_nonzero(use_bg) < 2 or not np.any(use_roi) or not np.any(use_target):
        raise ValueError(f"EMPTY_OR_NONFINITE_ROI: cavity={cavity} decoy={decoy}")

    mu_bg = float(np.mean(image[use_bg]))
    sigma_bg = float(np.std(image[use_bg], ddof=0))
    mu_target = float(np.mean(image[use_target]))
    cnr_signed = ((mu_target - mu_bg) / sigma_bg) if sigma_bg > 0 else float("nan")
    delta = image - mu_bg
    candidates = np.where(use_roi, np.abs(delta), -np.inf)
    flat = int(np.argmax(candidates))  # tie-breaking: first row-major pixel
    peak_idx = np.unravel_index(flat, image.shape)
    peak_abs = float(candidates[peak_idx])
    peak_sign = float(np.sign(delta[peak_idx])) if peak_abs > 0 else 0.0
    hit = bool(truth[peak_idx]) if peak_abs > 0 else False

    weights = np.where(use_roi, np.abs(delta), 0.0)
    mass = float(weights.sum())
    if mass > 0:
        mx = float((weights * geometry.x).sum() / mass)
        my = float((weights * geometry.y).sum() / mass)
        pe_r = math.hypot(mx-center[0], my-center[1])
        pe_percent = 100.0 * pe_r
        pe_mm = R_MM * pe_r
    else:
        pe_percent = pe_mm = float("nan")
    m = component_at_peak(peak_sign * delta, use_roi, peak_idx, peak_abs)
    area_m = int(m.sum())
    overlap = int(np.count_nonzero(m & target))
    area_gt = int(np.count_nonzero(target))
    dice = (2 * overlap / (area_m + area_gt)) if (area_m + area_gt) else float("nan")
    return dict(hit=hit, cnr=cnr_signed,
                abs_cnr=abs(cnr_signed), pe_percent_R=pe_percent, pe_mm=pe_mm,
                dice=dice, m_pixels=area_m, peak_abs=peak_abs, peak_sign=peak_sign,
                mu_bg=mu_bg, sigma_bg=sigma_bg, n_bg=int(np.count_nonzero(use_bg)),
                n_roi=int(np.count_nonzero(use_roi)),
                peak_row=int(peak_idx[0]), peak_col=int(peak_idx[1]))
