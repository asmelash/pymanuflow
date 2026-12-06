#!/usr/bin/env python3
"""
check_setup.py -- "does it work on THIS computer?"   Run:  python check_setup.py

1. prints your Python / numpy / scipy / matplotlib versions and whether pdflatex exists
2. runs each of the four study scripts ALONE in --quick mode, in a throw-away folder
3. tells you PASS/FAIL per study and, on failure, shows the last lines of the error
Send me the printed report if anything fails.
"""
import platform, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
print(f"Python {platform.python_version()} on {platform.system()}  ({sys.executable})")
for mod in ("numpy", "scipy", "matplotlib"):
    try:
        m = __import__(mod); print(f"  {mod:<11} {m.__version__}")
    except ImportError:
        print(f"  {mod:<11} MISSING  ->  pip install {mod}")
print(f"  pdflatex    {'found' if shutil.which('pdflatex') else 'NOT FOUND (needed only for the final paper.pdf; install TeX Live / MiKTeX)'}\n")

bad = 0
with tempfile.TemporaryDirectory() as tmp:
    for name in ("homer", "cavity", "poiseuille", "hopper"):
        script = HERE / "studies" / f"study_{name}.py"
        r = subprocess.run([sys.executable, str(script), "--quick", "--outdir", str(Path(tmp) / name)],
                           capture_output=True, text=True, cwd=tmp)
        figs = list((Path(tmp) / name / "figures").glob("*.pdf"))
        ok = r.returncode == 0 and figs and "FAIL" not in r.stdout
        bad += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] study_{name}.py   ({len(figs)} figures)")
        if not ok:
            print("      " + "\n      ".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
print("\nAll studies run on this computer." if not bad else f"\n{bad} study(ies) failed - see messages above.")
sys.exit(1 if bad else 0)
