from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import BM25Index,OfflineDenseIndex
from chapter8.rag import rewrite_query,make_multi_queries,multi_query_retrieve,multi_hop_retrieve,route_query

bm=BM25Index(DOCUMENTS); dense=OfflineDenseIndex(DOCUMENTS)
verbose='Could you please explain how the system can remember the question context and find the right supporting documents?'
print('Original:',verbose)
print('Rewritten:',rewrite_query(verbose))
print('Multi queries:',make_multi_queries('compare query rewriting and multi-query RAG'))
print('\nMulti-query retrieval:')
for r in multi_query_retrieve('how can a RAG system find supporting evidence',bm,dense): print(r['id'],r['title'],round(r['score'],4))
print('\nMulti-hop retrieval:')
for r in multi_hop_retrieve('how do retrieval metrics assess search quality and answer grounding',bm,dense): print(r['id'],r['title'],round(r['score'],4))
collections={cat:[d for d in DOCUMENTS if d['category']==cat] for cat in {d['category'] for d in DOCUMENTS}}
for q in ['How do we compute MAP?','How does chunk overlap work?','What is agentic RAG?']:
    print('Route:',q,'=>',route_query(q,collections))
