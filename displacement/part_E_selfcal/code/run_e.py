"""Waits for the test data, scores, then runs the tank check and the summary, one after another. Run again to resume."""
import subprocess, sys, time, ctypes
from base_paths import *
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); H = Path(__file__).parent; log = (E / "RUN_LOG.txt").open("a")
while len(list(DAT.glob("test_*.npz"))) < 5: time.sleep(5)
for a in (["test_e.py", "test"], ["tank_e.py"], ["agg_e.py"]):
    log.write(time.strftime("\n[%F %T] ") + " ".join(a) + "\n"); log.flush(); r = subprocess.run([sys.executable, "-u", *a], cwd=H, stdout=log, stderr=subprocess.STDOUT).returncode
    if r: log.write(f"STOP {a} exit {r}\n"); sys.exit(1)
log.write("ALL_E=DONE\n")
