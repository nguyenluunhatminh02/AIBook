from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
cmd=[sys.executable,str(ROOT/"scripts"/"run_offline_baseline.py")]
print("Running Chapter 4 offline smoke test:"," ".join(cmd),flush=True)
subprocess.run(cmd,cwd=ROOT,check=True)
print("Offline smoke test complete. Pretrained-model/API scripts are optional and are not run here.")
