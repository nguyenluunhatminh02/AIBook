"""Chapter 5.7 — topic representation: MMR demo and optional BERTopic blocks."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from common import class_tfidf

def mmr_select(candidates, relevance, term_vectors, diversity=0.35, top_n=8):
    """Simple MMR reranking over candidate term vectors (educational demo)."""
    selected=[]; remaining=list(range(len(candidates)))
    sims=cosine_similarity(term_vectors)
    while remaining and len(selected)<top_n:
        if not selected: best=max(remaining,key=lambda i: relevance[i])
        else:
            best=max(remaining,key=lambda i: (1-diversity)*relevance[i]-diversity*max(sims[i,j] for j in selected))
        selected.append(best); remaining.remove(best)
    return [candidates[i] for i in selected]

def main():
    p=ROOT/'outputs'/'offline_cluster_assignments.csv'
    if not p.exists():
        import runpy; runpy.run_path(str(ROOT/'scripts'/'02_text_clustering_pipeline.py'),run_name='__main__')
    df=pd.read_csv(p); topics,_,_=class_tfidf(df.text.tolist(),df.cluster.to_numpy(),top_n=20)
    rows=[]
    for topic,grp in df.groupby('cluster'):
        terms=[w for w,_ in topics[int(topic)]]
        if not terms: continue
        docs=grp.text.tolist()
        v=TfidfVectorizer(vocabulary=terms,stop_words='english').fit_transform(docs)
        centroid=np.asarray(v.mean(axis=0)).ravel()
        norm=np.linalg.norm(centroid) or 1.0
        relevance=centroid/norm
        term_vectors=v.T.toarray()
        selected=mmr_select(terms,relevance,term_vectors,diversity=.35,top_n=min(10,len(terms)))
        for rank,term in enumerate(selected,1): rows.append({'topic':int(topic),'rank':rank,'mmr_term':term})
    pd.DataFrame(rows).to_csv(ROOT/'outputs'/'offline_mmr_terms.csv',index=False)
    print(pd.DataFrame(rows).groupby('topic').mmr_term.apply(lambda s:', '.join(s)).to_string())
    print('\nFor production BERTopic representations, see docs/BERTopic_GUIDE.md and the optional blocks below:')
    print('from bertopic.representation import MaximalMarginalRelevance, KeyBERTInspired, TextGeneration')
if __name__=='__main__': main()
