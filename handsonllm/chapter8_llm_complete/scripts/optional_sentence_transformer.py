"""Optional pretrained dense retrieval using thenlper/gte-small."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import SentenceTransformerIndex
query='How can search find documents with similar meaning when wording differs?'
index=SentenceTransformerIndex(DOCUMENTS, model_name='thenlper/gte-small')
for hit in index.search(query,5): print(f"{hit['score']:.4f} | {hit['id']} | {hit['title']}")
