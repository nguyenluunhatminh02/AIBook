"""Optional local GGUF grounded generation. Requires a compatible GGUF model file."""
from pathlib import Path
import argparse, sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import BM25Index,OfflineDenseIndex,reciprocal_rank_fusion
from chapter8.rag import build_context,rag_prompt

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--model',required=True); parser.add_argument('--question',default='Why does RAG retrieve sources before generating an answer?'); parser.add_argument('--n-ctx',type=int,default=2048); parser.add_argument('--n-gpu-layers',type=int,default=0); args=parser.parse_args()
    try: from llama_cpp import Llama
    except ImportError as exc: raise SystemExit('Install optional dependency: pip install llama-cpp-python') from exc
    bm=BM25Index(DOCUMENTS); dense=OfflineDenseIndex(DOCUMENTS)
    hits=reciprocal_rank_fusion([bm.search(args.question,5),dense.search(args.question,5)],top_n=4)
    prompt=rag_prompt(args.question,build_context(hits))
    llm=Llama(model_path=args.model,n_ctx=args.n_ctx,n_gpu_layers=args.n_gpu_layers,verbose=False)
    out=llm.create_chat_completion(messages=[{'role':'user','content':prompt}],temperature=0.1,max_tokens=300)
    print(out['choices'][0]['message']['content'])
    print('\nRetrieved source IDs:',', '.join(d['id'] for d in hits))
if __name__=='__main__': main()
