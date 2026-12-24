import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; E = ROOT / "part_E_selfcal"; RES = E / "results"; DAT = E / "data"; sys.path.insert(0, str(ROOT / "part_D_geometry/code"))
