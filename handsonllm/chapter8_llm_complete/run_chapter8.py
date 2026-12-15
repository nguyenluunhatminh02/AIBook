from pathlib import Path
import argparse, subprocess, sys
ROOT=Path(__file__).resolve().parent
COMMANDS={
 'chunking':'01_data_chunking.py','dense':'02_dense_retrieval.py','hybrid':'03_hybrid_search.py',
 'rerank':'04_reranking.py','evaluate':'05_retrieval_evaluation.py','rag':'06_rag_grounding.py',
 'advanced':'07_advanced_rag.py','rag-eval':'08_rag_evaluation.py'
}
p=argparse.ArgumentParser(); p.add_argument('lesson',choices=list(COMMANDS)+['all']); args=p.parse_args()
if args.lesson=='all': script='run_all_offline.py'; path=ROOT/'scripts'/script
else: path=ROOT/'scripts'/COMMANDS[args.lesson]
subprocess.run([sys.executable,str(path)],cwd=ROOT,check=True)
