#!/usr/bin/env python3
"""Quick start: run the MSF-EIT network on one frame with failed electrodes.

Runs on CPU in a few seconds and needs no dataset. It uses the released code
unchanged:
  * msf/model_msf.py                 - the MSF network (locked architecture)
  * reports/_PILOT_S3/pilot_s3_p0.py - fault_sets() and masked_class(), the
                                       exact fault-mask path used by MSF-FA
  * reports/_PILOT_S2/pilot_runner.py - model class with the support head,
                                       needed only to load a fine-tuned checkpoint
  * ref/protocol_adj208.npz, ref/j2c2_info.npz - 16-electrode adjacent protocol

The input here is a random 208-channel vector and the weights are random unless
--checkpoint is given, so the image is not a reconstruction. The script checks
the property MSF-FA relies on: values on channels removed by the fault mask do
not change the output.

Usage:
    python examples/quickstart.py
    python examples/quickstart.py --faults 1 9 --checkpoint MSF-FA_epoch_08.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msf import model_msf  # noqa: E402


def load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--faults", type=int, nargs="*", default=[1],
                    help="failed electrodes, 1-based (0, 1 or 2 electrodes; default: 1)")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="optional MSF / MSF-FA checkpoint (.pt with model_state_dict)")
    args = ap.parse_args()
    if len(args.faults) > 2 or any(not 1 <= e <= 16 for e in args.faults):
        ap.error("give at most two electrode numbers in 1..16")

    torch.manual_seed(0)
    p0 = load_module("pilot_s3_p0", "reports/_PILOT_S3/pilot_s3_p0.py")
    inj, meas, angles, _, _ = model_msf.load_geometry(ROOT)
    sets, _, bad = p0.fault_sets(inj, meas)
    S = tuple(sorted(e - 1 for e in args.faults))
    k = sets.index(S)
    mask = torch.from_numpy(bad[k])                    # True = channel removed
    print(f"Fault set (1-based): {[e + 1 for e in S] or 'none'}; "
          f"{int(mask.sum())} of 208 channels removed, {int((~mask).sum())} kept")

    base = model_msf.MSFEIT
    state = None
    if args.checkpoint is not None:
        ck = torch.load(args.checkpoint, map_location="cpu")
        state = ck["model_state_dict"]
        if any(key.startswith("support_head.") for key in state):
            # Fine-tuned checkpoints (S2/S3) carry a second, support-map head;
            # the class is defined in reports/_PILOT_S2/pilot_runner.py.
            from msf import baselines
            s2 = load_module("pilot_runner_s2", "reports/_PILOT_S2/pilot_runner.py")
            base = s2.classes(baselines, model_msf)[1]
    model = p0.masked_class(base)(root=ROOT).eval()
    if state is not None:
        model.load_state_dict(state)
        print(f"Loaded {args.checkpoint.name} ({ck.get('method')}, epoch {ck.get('epoch')})")
    print(f"MSF parameters: {model.nparams():,}")

    def image(z):
        out = model(z, key_padding_mask=mask[None])
        return out[0] if isinstance(out, tuple) else out   # (conductivity, support) for S2/S3

    z = torch.randn(1, 208)                            # V1-scaled frame difference
    with torch.no_grad():
        img = image(z)                                  # (1, 64, 64), zero outside the disk
        z_alt = z.clone()
        z_alt[:, mask] = 1e3 * torch.randn(1, int(mask.sum()))
        img_alt = image(z_alt)
    err = (img - img_alt).abs().max().item()
    print(f"Image shape {tuple(img.shape)}; max change when removed channels are altered: {err:.2e}")
    if mask.any():
        assert err < 1e-5, "removed channels leaked into the output"
    print("QUICKSTART=PASS")


if __name__ == "__main__":
    main()
