from pathlib import Path
import subprocess, sys
HERE=Path(__file__).resolve().parent
SCRIPTS=HERE/'scripts'
steps=[
 '01_model_selection_and_generation.py','02_decoding_parameters.py','03_prompt_components.py',
 '04_instruction_and_few_shot.py','05_prompt_chains.py','06_reasoning_strategies.py','07_output_verification.py'
]
for name in steps:
 print(f"\n{'='*18} {name} {'='*18}",flush=True)
 subprocess.run([sys.executable,str(SCRIPTS/name)],check=True,cwd=HERE)
print('\nAll offline labs completed. Note that model inference was not performed.')
