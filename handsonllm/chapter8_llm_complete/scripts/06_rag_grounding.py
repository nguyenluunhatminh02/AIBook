from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import OfflineDenseIndex,BM25Index,reciprocal_rank_fusion
from chapter8.rag import extractive_answer

question='Why do RAG systems split long documents into overlapping chunks?'
dense=OfflineDenseIndex(DOCUMENTS); bm=BM25Index(DOCUMENTS)
results=reciprocal_rank_fusion([dense.search(question,5),bm.search(question,5)],top_n=4)
answer=extractive_answer(question,results)
print('QUESTION:',question)
print('\nRETRIEVED SOURCES:')
for s in answer['sources']: print(f"[{s['id']}] {s['title']}\n{s['text']}\n")
print('PROMPT TO SEND TO A GENERATIVE MODEL:\n')
print(answer['prompt_for_llm'])
(ROOT/'outputs').mkdir(exist_ok=True)
(ROOT/'outputs'/'rag_offline_evidence.json').write_text(json.dumps(answer,indent=2),encoding='utf-8')
