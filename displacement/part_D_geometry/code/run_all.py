"""Runs all steps of part D in order, one process at a time. Run it again after an interruption: finished steps are skipped."""
import ctypes, csv, datetime, hashlib, json, re, shutil, subprocess, sys, zipfile
from cfg import *
H = Path(__file__).resolve().parent; LOG = OUT / "RUN_LOG.txt"; ST = OUT / "state"; ST.mkdir(exist_ok=True); T0 = datetime.datetime.now(datetime.timezone.utc)
def say(s): 
    print(s, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(s + "\n")
def stop(s): say("STOP: " + s); sys.exit(1)
def driver_reset():
    if os.name != "nt": return False
    r = subprocess.run(["wevtutil", "qe", "System", f"/q:*[System[Provider[@Name='nvlddmkm'] and TimeCreated[@SystemTime>='{T0:%Y-%m-%dT%H:%M:%S.000Z}']]]", "/c:3", "/rd:true", "/f:text"], capture_output=True, text=True, errors="replace"); return "Event ID" in r.stdout
def run(tag, args, cwd=H, need=None):
    f = ST / (re.sub(r"\W+", "_", tag) + ".done")
    if f.exists(): return f.read_text(encoding="utf-8")
    say(f"\n[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {tag}: python {' '.join(args)}"); out = []
    p = subprocess.Popen([sys.executable, "-u", *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    try:
        for l in p.stdout: say(l.rstrip()); out.append(l)
        p.wait()
    except KeyboardInterrupt: p.kill(); stop("interrupted; run again to continue")
    t = "".join(out)
    if driver_reset(): stop("the NVIDIA driver logged an error during this step (Event Viewer, nvlddmkm).")
    if p.returncode or (need and need not in t): stop(f"{tag} failed (exit {p.returncode}). See RUN_LOG.txt.")
    f.write_text(t, encoding="utf-8"); return t
def smoke():
    f = ST / "smoke_est.json"
    if f.exists(): return json.loads(f.read_text())
    h = 0; half = 2 if TINY else 100
    for a in ARMS:
        w = CK / f"smoke_{a}_s42"; t = run(f"smoke {a}", ["train_d.py", a, "42", "--smoke"], need="SMOKE_RATE"); r = float(re.search(r"SMOKE_RATE ([\d.e+-]+)", t)[1])
        if not (w / "full.csv").exists(): shutil.copy(w / "steps.csv", w / "full.csv")
        run(f"smoke resume {a}", ["train_d.py", a, "42", "--smoke", str(half)], need="SMOKE_RATE"); A, B = [[float(x[1]) for x in list(csv.reader((w / q).open()))[1:]] for q in ("full.csv", "steps.csv")]
        n = min(3, len(A) - half); e = max(abs(A[i] - B[i]) / abs(A[i]) for i in range(half, half + n)); ok = len(A) == len(B) and e <= 1e-5; say(f"GATE_D7={'PASS' if ok else 'FAIL'} {a}: loss after resume differs by {e:.1e} (first {n} steps), {max(abs(x - y) / abs(x) for x, y in zip(A, B)):.1e} (all); {r:.2f} step/s")
        if not ok: stop("gate D7")
        h += len(SEEDS) * plan(a)[0] / r / 3600
    f.write_text(json.dumps(h)); return h
def main():
    lock = OUT / "run.lock"
    try: import msvcrt; lk = lock.open("w"); msvcrt.locking(lk.fileno(), msvcrt.LK_NBLCK, 1); ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except OSError: stop("another run_all.py is running")
    if not TINY and not (ST / "agreed").exists():
        print("\nThis run uses the GPU for hours.\nSave all open work and close other GPU programs first.")
        if input("Type YES to start: ").strip().upper() != "YES": sys.exit(0)
        (ST / "agreed").write_text("yes")
    run("versions", ["-c", "import sys,numpy,scipy,torch;print(sys.version);print(numpy.__version__,scipy.__version__,torch.__version__,torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"])
    run("gates D1 D6", ["gen_d.py", "gate"], need="GATE_D6=PASS"); run("gates D2-D5", ["gates_d.py"], need="GATES=PASS")
    bg = None if TINY or (ST / "data_train.done").exists() else subprocess.Popen([sys.executable, "-u", "gen_d.py", "train"], cwd=H, stdout=(OUT / "gen_train.log").open("a"), stderr=subprocess.STDOUT)   # CPU only, beside part C
    if not TINY:
        for q in ("c1_summary.csv", "c1_strata.csv"):
            if not (C / q.replace(".csv", "_5000.csv")).exists(): shutil.copy(C / q, C / q.replace(".csv", "_5000.csv"))
        run("part C c1", ["evalc.py", "c1", "5000", "10000"], C, "SHARD=DONE"); run("part C c1 summary", ["agg.py", "c1"], C, "cases 10000"); run("part C c2 a", ["evalc.py", "c2", "0", "1000"], C, "SHARD=DONE"); run("part C c2 b", ["evalc.py", "c2", "1000", "2000"], C, "SHARD=DONE"); run("part C c2 summary", ["agg.py", "c2"], C, "EVAL=DONE")
    if bg: say("waiting for the training data (gen_train.log)"); bg.wait()
    for s in ("train", "val"): run(f"data {s}", ["gen_d.py", s], need="GEN=DONE")
    run("operators", ["pool.py"], need="POOL=DONE"); h = smoke(); say(f"\nESTIMATED TRAINING TIME: {h:.1f} hours (validation not included)")
    if h > 24 and "--long" not in sys.argv: stop("estimate above 24 hours. To accept it: python run_all.py --long")
    for s in SEEDS:
        for a in ARMS: run(f"train {a} {s}", ["train_d.py", a, str(s)], need=None)
    run("data test", ["gen_d.py", "test"], need="GEN=DONE"); run("test", ["test_d.py"], need="TEST=DONE"); run("timing", ["time_d.py"], need="TIMING=DONE"); run("summary", ["agg_d.py"], need="AGG=DONE")
    z = OUT / "MSF_partD_results.zip"; tmp = z.with_suffix(".tmp"); fs = [LOG, *H.glob("*.py"), *RES.glob("*.csv"), *RES.glob("*.md"), *RES.glob("*.json"), *RES.glob("*.txt"), RES / "test_cases.npz", *CK.glob("*/steps.csv"), *CK.glob("*/val.csv"), *CK.glob("*/DONE")] + ([] if TINY else [*C.glob("c1_*"), *C.glob("c2_*")]); dv = OUT / "DEVIATIONS.md"; fs += [dv] if dv.exists() else []
    say("ALL=DONE")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as q:
        for f in fs: q.write(f, f.relative_to(ROOT))
    os.replace(tmp, z); print("Results:", z)
if __name__ == "__main__": main()
