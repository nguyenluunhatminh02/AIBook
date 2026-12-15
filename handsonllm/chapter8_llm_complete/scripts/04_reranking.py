from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import BM25Index, OfflineDenseIndex, heuristic_rerank

query='how precise was the science in the film'
# The book uses an Interstellar example and a cross-encoder reranker. Here we show
# the two-stage structure with an explicitly labelled heuristic offline reranker.
bm=BM25Index(DOCUMENTS); dense=OfflineDenseIndex(DOCUMENTS)
candidates=bm.search(query,top_k=12)
reranked=heuristic_rerank(query,candidates,dense,bm,top_k=5)
print('First stage candidates:')
for x in candidates[:5]: print(f"{x['score']:.3f} {x['id']} {x['title']}")
print('\nHeuristic second-stage ordering (not a learned cross-encoder):')
for x in reranked: print(f"{x['score']:.3f} {x['id']} {x['title']}")
print('\nFor a learned reranker, see scripts/optional_cross_encoder.py.')
