"""Run all offline Chapter 8 demos and generate output artifacts."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=['01_data_chunking.py','02_dense_retrieval.py','03_hybrid_search.py','04_reranking.py','05_retrieval_evaluation.py','06_rag_grounding.py','07_advanced_rag.py','08_rag_evaluation.py','09_make_figures.py']
for name in SCRIPTS:
    print('\n'+'='*78+'\nRUNNING '+name+'\n'+'='*78,flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],cwd=ROOT,check=True)
print('\nAll offline Chapter 8 labs completed.')
