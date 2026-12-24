"""Settings of part D. PARTD_TINY=1 gives a small trial in tiny/ that checks the code only."""
import os, sys
from pathlib import Path
TINY = os.environ.get("PARTD_TINY") == "1"
D = Path(__file__).resolve().parent.parent; ROOT = D.parent; C = ROOT / "part_C_newtest"; TB = ROOT / "part_B_tank"
OUT = D / "tiny" if TINY else D; DATA, CK, RES = OUT / "data", OUT / "checkpoints", OUT / "results"
for p in (DATA, CK, RES): p.mkdir(parents=True, exist_ok=True)
for p in (C, TB / "runtime"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
DEV = "cuda"; WORKERS = 4 if TINY else 20
SEEDS = (42, 43, 44); ARMS = ("MSF-geo", "MSF-nom", "B2-geo", "B2-nom", "ZF"); INIT = {"MSF-geo": "MSF-FA", "MSF-nom": "MSF-FA", "B2-geo": "B2-FA", "B2-nom": "B2-FA"}
#            cases, seed, cases per geometry
SPLIT = dict(train=(160000, 20261301, 40), val=(2000, 20261302, 4), test=(5000, 20261303, 1))
if TINY: SPLIT = dict(train=(80, 20261301, 40), val=(4, 20261302, 4), test=(4, 20261303, 1)); SEEDS = (42,)
DTEST = (0, 2, 4, 7); DMAX = 7.; ERR = (1., 2.); SHARD = 40 if TINY else 2000; TCH = 2 if TINY else 100
BATCH, MICRO = (4, 2) if TINY else (128, 32)       # B2 has BatchNorm: the original microbatch of 32 is kept
def plan(arm):                                     # total steps, warm-up, steps between validations, body lr, head lr
    if TINY: return 6, 2, 3, *((3e-4, 3e-4) if arm == "ZF" else (1e-4, 1e-3))
    return (40000, 2000, 5000, 3e-4, 3e-4) if arm == "ZF" else (10000, 300, 1250, 1e-4, 1e-3)
SAVE = 3 if TINY else 500
A_F2, C_F2 = 0.024144978216174416, 0.006710749397320164   # F2 constants of the original branch-normalised image loss
