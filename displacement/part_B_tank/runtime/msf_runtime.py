"""Standalone inference for GN (reduced rows), B2-FA and MSF-FA, matching the locked MSF-EIT pipeline.

Input per frame: raw = v_obj - v_ref (208, protocol order), ref = v_ref (208), and a fault set
(tuple of 0-based detached electrodes, up to 3). Processing (as in the locked FaultInputs.batch):
  gain g = R_sim(S) / ||ref[A(S)]||  (R_sim for |S| <= 2 from fault_gain.npz)
  calibrated = g * raw, failed channels set to 0
  MSF-FA: z = clip((calibrated - mean) / std, -8, 8), z[bad] = 0, key padding mask = bad
  GN / B2-FA: GN image = R_S @ calibrated[A] (float32), R_S from the exact Woodbury update
Gate: run gates_tank.py; it reproduces images of the registered models on lymph phantom frames.
"""
import itertools
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FZ = HERE / "frozen"
SETS = [()] + [(i,) for i in range(16)] + list(itertools.combinations(range(16), 2))


class Runtime:
    def __init__(self, ckpt_dir, device="cpu", threads=4):
        torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.ckpt_dir = Path(ckpt_dir)
        p = np.load(FZ / "protocol_adj208.npz")
        self.inj, self.meas = p["inj"].astype(int), p["meas"].astype(int)
        j = np.load(FZ / "j2c2_info.npz")
        self.angles = j["elec_angle_rad"].astype(np.float64)
        sc = np.load(FZ / "V1_C_F1F2_50.npz")
        self.mean, self.std = sc["mean"].astype(np.float64), sc["std"].astype(np.float64)
        self.R_sim = np.load(FZ / "fault_gain.npz")["R_sim"].astype(np.float64)
        fs = np.load(FZ / "fault_sets.npz")
        self.kpm = fs["key_padding_mask"].astype(bool)
        r = np.load(FZ / "R_gn_hpf.npz")
        self.R = r["R"].astype(np.float64)
        self.idx = r["linear_index_matlab_1based"].astype(np.int64).ravel() - 1
        self.disk = r["disk_mask"].astype(bool)
        f = np.load(FZ / "gn_factors.npz")
        Re = np.linalg.solve(f["J"].T @ f["J"] + float(f["lambda"]) ** 2 * f["RtR"], f["J"].T)
        self.G = f["J"] @ Re
        self._models = {}

    # ---- fault sets
    def bad_mask(self, S):
        S = set(S)
        return np.array([bool({self.inj[c, 0], self.inj[c, 1], self.meas[c, 0], self.meas[c, 1]} & S) for c in range(208)])

    def fault_id(self, S):
        S = tuple(sorted(S))
        return SETS.index(S) if S in SETS else None

    def R_S(self, bad):
        A, F = np.flatnonzero(~bad), np.flatnonzero(bad)
        if F.size == 0:
            return self.R
        return self.R[:, A] + self.R[:, F] @ np.linalg.solve(np.eye(F.size) - self.G[np.ix_(F, F)], self.G[np.ix_(F, A)])

    # ---- inputs
    def calibrate(self, raw, ref, S):
        bad = self.bad_mask(S)
        k = self.fault_id(S)
        if k is None:
            raise ValueError(f"No R_sim gain for fault set {S} (|S| > 2)")
        assert np.array_equal(bad, self.kpm[k]), "FAULT_MASK_PARITY"
        norm = float(np.linalg.norm(ref if k == 0 else ref[~bad]))
        g = float(self.R_sim[k] / norm)
        cal = g * (raw if k == 0 else np.where(bad, 0.0, raw))
        return cal, bad, g

    def gn_image(self, cal, bad):
        RS = torch.from_numpy(np.ascontiguousarray(self.R_S(bad), dtype=np.float32))
        x = torch.from_numpy(np.ascontiguousarray(cal[~bad] if bad.any() else cal, dtype=np.float32))
        inside = torch.nn.functional.linear(x[None], RS)[0].numpy()
        img = np.zeros(64 * 64, np.float32)
        img[self.idx] = inside
        return img.reshape(64, 64, order="F")

    # ---- models
    def model(self, name, seed):
        key = (name, seed)
        if key in self._models:
            return self._models[key]
        import sys
        sys.path.insert(0, str(HERE))
        from msf import baselines as b, model_msf as m
        import wrappers as w
        P, Q = w.classes(b, m)
        ck = torch.load(self.ckpt_dir / f"{name}_s{seed}.pt", map_location="cpu", weights_only=True)
        assert ck["method"] == name, "CK_METHOD"
        st = ck["model_state_dict"]
        if name.startswith("B2"):
            net = P(float(st["gn_std"].item()))
        else:
            net = w.masked_class(Q)(config=m.CFG, inj=self.inj, meas=self.meas, angles=self.angles)
        net.load_state_dict(st, strict=True)
        net = net.float().to(self.device).eval()
        self._models[key] = net
        return net

    @torch.inference_mode()
    def predict(self, name, seed, raw, ref, S):
        """Returns (image 64x64, support logits 64x64 or None, gain)."""
        cal, bad, g = self.calibrate(np.asarray(raw, np.float64), np.asarray(ref, np.float64), S)
        if name == "GN":
            return self.gn_image(cal, bad), None, g
        net = self.model(name, seed)
        if name.startswith("MSF"):
            z = np.clip((cal - self.mean) / self.std, -8, 8).astype(np.float32)
            z[bad] = 0.0
            zt = torch.from_numpy(z[None]).to(self.device)
            im, s = net(zt, key_padding_mask=torch.from_numpy(bad[None]).to(self.device))
        else:
            gn = torch.from_numpy(self.gn_image(cal, bad)[None]).to(self.device)
            im, s = net(gn)
        return im[0].cpu().numpy(), s[0].cpu().numpy(), g
