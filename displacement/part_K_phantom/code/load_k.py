"""Voltages of the four limb phantoms: V[bsa] = (frequencies, 208) in the channel order of the protocol. Rows of a sheet: 16 drives x 16 measuring pairs."""
import sys; from pathlib import Path
import numpy as np
K = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(K / "code")); from xl import read
P = np.load(K.parent / "part_A_checks/run/gn/protocol_adj208.npz"); inj, meas = P["inj"].astype(int), P["meas"].astype(int)
pair = lambda a: np.where((a[:, 0] + 1) % 16 == a[:, 1], a[:, 0], a[:, 1])   # pair j = electrodes j, j+1
di, mj = pair(inj), pair(meas); FREQ = []; SHEET = {3: "4Hole_3%", 5: "4Hole_5%", 7: "4Hole_7%", 9: "4Hole_9%"}
def load():
    W = read(K / "data/Phantom.xlsx"); V = {}
    for b, s in SHEET.items(): FREQ[:] = [int(float(str(x).replace("kHz", ""))) for x in W[s][0][1:17]]; A = np.array([[np.nan if x is None else x for x in (r + [None] * 17)[1:17]] for r in W[s][1:257]], float).T.reshape(16, 16, 16); V[b] = A[:, di, mj]
    return V
