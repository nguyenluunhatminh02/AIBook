"""Optional learned cross-encoder reranking of a BM25 shortlist."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import BM25Index,cross_encoder_rerank
query='How do overlapping chunks preserve context around a passage?'
candidates=BM25Index(DOCUMENTS).search(query,top_k=12)
for hit in cross_encoder_rerank(query,candidates,top_k=5): print(f"{hit['score']:.4f} | {hit['id']} | {hit['title']}")
