"""Canonical-style BERTopic run on the book's ArXiv NLP dataset.

Requires internet and optional dependencies in requirements-full.txt.
"""
import argparse
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=5000,help='Use a subset for a first run; full book corpus has ~44,949 abstracts')
    p.add_argument('--min-cluster-size',type=int,default=50)
    p.add_argument('--embedding-model',default='thenlper/gte-small')
    args=p.parse_args()
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    from hdbscan import HDBSCAN
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    ds=load_dataset('maartengr/arxiv_nlp')['train']
    docs=list(ds['Abstracts'][:args.limit]); titles=list(ds['Titles'][:args.limit])
    encoder=SentenceTransformer(args.embedding_model)
    embeddings=encoder.encode(docs,show_progress_bar=True,convert_to_numpy=True)
    umap_model=UMAP(n_components=5,min_dist=0.0,metric='cosine',random_state=42)
    hdbscan_model=HDBSCAN(min_cluster_size=args.min_cluster_size,metric='euclidean',cluster_selection_method='eom',prediction_data=True)
    vectorizer_model=CountVectorizer(stop_words='english',ngram_range=(1,2),min_df=5)
    topic_model=BERTopic(embedding_model=encoder,umap_model=umap_model,hdbscan_model=hdbscan_model,
                         vectorizer_model=vectorizer_model,calculate_probabilities=False,verbose=True)
    topics,probs=topic_model.fit_transform(docs,embeddings)
    info=topic_model.get_topic_info()
    info.to_csv(ROOT/'outputs'/'bertopic_arxiv_topic_info.csv',index=False)
    assignments=pd.DataFrame({'title':titles,'abstract':docs,'topic':topics})
    assignments.to_csv(ROOT/'outputs'/'bertopic_arxiv_assignments.csv',index=False)
    print(info.head(20).to_string(index=False))
    print('Saved BERTopic model and topic tables.')
    topic_model.save(str(ROOT/'outputs'/'bertopic_model'),serialization='safetensors',save_ctfidf=True,save_embedding_model=args.embedding_model)
if __name__=='__main__': main()
