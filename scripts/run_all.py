"""Rebuild every result and figure from the snapshots in data/raw/ (about 4 minutes)."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("stage1_data.py", "stage2_backtest.py", "stage3_hedging.py"):
    t = time.time()
    print(f"=== {script}")
    subprocess.run([sys.executable, str(HERE / script)], check=True)
    print(f"=== {script} done in {time.time() - t:.0f}s\n")
