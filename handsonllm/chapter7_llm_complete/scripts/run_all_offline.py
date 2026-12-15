from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for name in ['01_quantization_and_gguf.py','02_prompt_templates_and_chains.py','03_conversation_memory.py','04_agents_and_react.py','05_integrated_system.py','06_chapter7_review.py']:
    print(f'\n===== {name} =====',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],cwd=ROOT,check=True)
print('\nAll Chapter 7 offline labs completed.')
