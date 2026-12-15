"""Optional FAISS approximate/efficient vector index using pretrained GTE embeddings."""
from pathlib import Path
import sys, numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS

def main():
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit('Install requirements-full.txt first (faiss-cpu + sentence-transformers).') from exc
    model=SentenceTransformer('thenlper/gte-small')
    texts=[d['title']+'. '+d['text'] for d in DOCUMENTS]
    vectors=model.encode(texts,normalize_embeddings=True,convert_to_numpy=True).astype('float32')
    index=faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    query='How do overlapping chunks preserve context?'
    q=model.encode([query],normalize_embeddings=True,convert_to_numpy=True).astype('float32')
    scores,ids=index.search(q,5)
    for score,idx in zip(scores[0],ids[0]): print(round(float(score),4),DOCUMENTS[int(idx)]['id'],DOCUMENTS[int(idx)]['title'])
    print('Index vectors:',index.ntotal,'Dimensions:',index.d)

if __name__=='__main__': main()
