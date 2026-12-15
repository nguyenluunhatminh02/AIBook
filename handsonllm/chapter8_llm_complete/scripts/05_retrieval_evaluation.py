from pathlib import Path
import sys,csv
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS,QUERIES
from chapter8.retrieval import BM25Index,OfflineDenseIndex,reciprocal_rank_fusion
from chapter8.metrics import precision_at_k,recall_at_k,average_precision,reciprocal_rank,ndcg_at_k,mean_average_precision
bm=BM25Index(DOCUMENTS); dense=OfflineDenseIndex(DOCUMENTS)
methods={'bm25':lambda q:bm.search(q,10),'dense_proxy':lambda q:dense.search(q,10),'hybrid_rrf':lambda q:reciprocal_rank_fusion([bm.search(q,10),dense.search(q,10)],top_n=10)}
rows=[]
for method,fn in methods.items():
    rankings={}; qrels={}
    for q in QUERIES:
        results=fn(q['query']); ids=[x['id'] for x in results]
        rankings[q['query']]=ids; qrels[q['query']]=q['relevant']
        rows.append({'method':method,'query':q['query'],'P@5':precision_at_k(ids,q['relevant'],5),'R@5':recall_at_k(ids,q['relevant'],5),'AP@10':average_precision(ids,q['relevant'],10),'MRR':reciprocal_rank(ids,q['relevant'])})
    print(method,'MAP@10=',round(mean_average_precision(rankings,qrels,k=10),4))
(ROOT/'outputs').mkdir(exist_ok=True)
with (ROOT/'outputs'/'retrieval_metrics_per_query.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
summary=[]
for method in methods:
    part=[r for r in rows if r['method']==method]
    summary.append({'method':method,'mean_P@5':sum(r['P@5'] for r in part)/len(part),'mean_R@5':sum(r['R@5'] for r in part)/len(part),'MAP@10':sum(r['AP@10'] for r in part)/len(part),'mean_MRR':sum(r['MRR'] for r in part)/len(part)})
with (ROOT/'outputs'/'retrieval_metrics_summary.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
print(summary)
