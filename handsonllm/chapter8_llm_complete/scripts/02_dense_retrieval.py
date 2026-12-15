from pathlib import Path
import sys, csv
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import OfflineDenseIndex, BM25Index

query='why do semantic search systems use embeddings'
dense=OfflineDenseIndex(DOCUMENTS)
bm25=BM25Index(DOCUMENTS)
for label, results in [('Offline dense proxy',dense.search(query,5)),('BM25 lexical',bm25.search(query,5))]:
    print('\n'+label)
    for r in results: print(f"{r['score']:.4f} | {r['id']} | {r['title']}")
out=ROOT/'outputs'; out.mkdir(exist_ok=True)
rows=[]
for method, results in [('dense',dense.search(query,10)),('bm25',bm25.search(query,10))]:
    for rank,r in enumerate(results,1): rows.append({'method':method,'rank':rank,'doc_id':r['id'],'title':r['title'],'score':r['score']})
with (out/'dense_vs_bm25.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
