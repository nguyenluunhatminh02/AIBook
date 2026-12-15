from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
scripts=['offline_supervised_classification.py','offline_setfit_mechanics.py','offline_mlm_mechanics.py','offline_ner_alignment.py']
for script in scripts:
 print(f'\n===== {script} =====',flush=True)
 subprocess.run([sys.executable,str(ROOT/'scripts'/script)],check=True,cwd=ROOT)
print('\nAll offline labs completed.')
