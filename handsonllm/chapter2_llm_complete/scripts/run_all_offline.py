from __future__ import annotations
import subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
commands=[
 [sys.executable,str(ROOT/'scripts/tokenization_demo.py')],
 [sys.executable,str(ROOT/'scripts/word2vec_song_recommender.py')],
 [sys.executable,str(ROOT/'scripts/sentence_embeddings_demo.py')],
 [sys.executable,str(ROOT/'scripts/check_environment.py')],
]
env=os.environ.copy()
env["PYTHONPATH"] = str(ROOT/"src") + os.pathsep + env.get("PYTHONPATH", "")
for cmd in commands:
 print('\n'+'='*80+'\nRUN:', ' '.join(cmd))
 subprocess.run(cmd,cwd=ROOT,check=True,env=env)
print('\nAll default offline labs completed.')
print('Optional network/model labs: tokenization_demo.py --hf; contextual_embeddings.py; sentence_embeddings_demo.py --pretrained')
