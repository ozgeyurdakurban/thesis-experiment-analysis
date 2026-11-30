"""
run_all.py -- runs every analysis script in the right order.

Usage:  python run_all.py            (everything, about 2-3 hours)
        python run_all.py 17 18      (only the scripts whose number starts with 17 or 18)

Each script is started as a separate program, so one failure does not hide
another: the summary at the end lists which steps worked.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORDER = ["00", "01", "02", "03", "03b", "04", "05", "05b", "06", "07", "08", "09", "10", "11",
         "12", "13", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26",
         "27", "28", "29", "14", "30"]          # figures (14) last, because they read later results
EXTRA_ARGS = {"05b": [["A", "200"], ["B", "200"]]}   # the bootstrap runs twice

wanted = sys.argv[1:]
summary = []
for step in ORDER:
    if wanted and not any(step == w or step.startswith(w) for w in wanted):
        continue
    script = next(p for p in sorted((ROOT / "scripts").glob(f"{step}_*.py")))
    for args in EXTRA_ARGS.get(step, [[]]):
        t0 = time.time()
        print(f"\n=== {script.name} {' '.join(args)} ===", flush=True)
        ok = subprocess.run([sys.executable, str(script)] + args, cwd=ROOT).returncode == 0
        summary.append((script.name + (" " + " ".join(args) if args else ""), ok, time.time() - t0))
print("\nSUMMARY")
for name, ok, sec in summary:
    print(f"  {'ok    ' if ok else 'FAILED'} {name:55s} {sec / 60:6.1f} min")
