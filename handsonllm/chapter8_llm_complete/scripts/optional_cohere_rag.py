"""Optional Cohere v2 implementation: embed -> retrieve -> rerank -> grounded chat.

Requires COHERE_API_KEY and `pip install -r requirements-api.txt`.
API model IDs can be changed with COHERE_EMBED_MODEL, COHERE_RERANK_MODEL,
COHERE_CHAT_MODEL. This file targets Cohere's current v2 Python SDK.
"""
from pathlib import Path
import os, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from chapter8.data import DOCUMENTS

def main():
    api_key=os.getenv('COHERE_API_KEY')
    if not api_key:
        raise SystemExit('Set COHERE_API_KEY in your environment; never commit API keys.')
    try:
        import cohere
    except ImportError as exc:
        raise SystemExit('Install Cohere SDK with: pip install -r requirements-api.txt') from exc
    client=cohere.ClientV2(api_key=api_key)
    embed_model=os.getenv('COHERE_EMBED_MODEL','embed-v5.0-fast')
    rerank_model=os.getenv('COHERE_RERANK_MODEL','rerank-v5.0-fast')
    chat_model=os.getenv('COHERE_CHAT_MODEL','command-a-plus-05-2026')
    question='Why do RAG systems split long documents into overlapping chunks?'
    doc_texts=[d['title']+'. '+d['text'] for d in DOCUMENTS]
    doc_response=client.embed(model=embed_model,texts=doc_texts,input_type='search_document',embedding_types=['float'])
    query_response=client.embed(model=embed_model,texts=[question],input_type='search_query',embedding_types=['float'])
    doc_vectors=np.asarray(doc_response.embeddings.float,dtype=np.float32)
    query_vector=np.asarray(query_response.embeddings.float[0],dtype=np.float32)
    doc_vectors=doc_vectors/(np.linalg.norm(doc_vectors,axis=1,keepdims=True)+1e-12)
    query_vector=query_vector/(np.linalg.norm(query_vector)+1e-12)
    scores=doc_vectors @ query_vector
    candidate_ids=np.argsort(scores)[::-1][:12]
    candidates=[DOCUMENTS[i] for i in candidate_ids]
    candidate_texts=[d['title']+'. '+d['text'] for d in candidates]
    reranked=client.rerank(model=rerank_model,query=question,documents=candidate_texts,top_n=4)
    chosen=[candidates[item.index] for item in reranked.results]
    chat_documents=[{'data':{'title':d['title'],'snippet':d['text'],'source_id':d['id']}} for d in chosen]
    response=client.chat(model=chat_model,messages=[{'role':'user','content':question}],documents=chat_documents)
    print('QUESTION:',question)
    print('\nANSWER:\n',response.message.content[0].text)
    print('\nCITATIONS:')
    for citation in (getattr(response.message,'citations',None) or []):
        print(citation)
    print('\nRetrieved document IDs:',[d['id'] for d in chosen])

if __name__=='__main__':
    main()
