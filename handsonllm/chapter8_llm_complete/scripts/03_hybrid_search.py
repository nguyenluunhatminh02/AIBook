from pathlib import Path
import sys, csv
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import OfflineDenseIndex,BM25Index,reciprocal_rank_fusion

query='how can keyword search and vector search work together'
dense=OfflineDenseIndex(DOCUMENTS); bm25=BM25Index(DOCUMENTS)
d=dense.search(query,10); b=bm25.search(query,10); hybrid=reciprocal_rank_fusion([d,b],top_n=10)
for name,results in [('Dense',d),('BM25',b),('RRF hybrid',hybrid)]:
    print('\n'+name)
    for i,r in enumerate(results[:5],1): print(i,r['id'],r['title'],f"{r['score']:.4f}")
rows=[]
for method,results in [('dense',d),('bm25',b),('rrf',hybrid)]:
    for rank,r in enumerate(results,1): rows.append({'method':method,'rank':rank,'doc_id':r['id'],'title':r['title'],'score':r['score']})
(ROOT/'outputs').mkdir(exist_ok=True)
with (ROOT/'outputs'/'hybrid_search_comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
