"""Chapter 5.2–5.4 — lightweight offline text clustering pipeline."""
import sys,json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from common import load_offline_corpus,fit_offline_pipeline,evaluate_clusters

def main():
    df=load_offline_corpus()
    vectorizer,X_tfidf,svd,X_reduced,model,labels=fit_offline_pipeline(df.text.tolist())
    metrics=evaluate_clusters(labels,df.synthetic_topic,X_reduced)
    df['cluster']=labels
    df.to_csv(ROOT/'outputs'/'offline_cluster_assignments.csv',index=False)
    pd.DataFrame([metrics]).to_csv(ROOT/'outputs'/'offline_clustering_metrics.csv',index=False)
    np.save(ROOT/'outputs'/'offline_reduced_embeddings.npy',X_reduced)
    # 2D visualization projection is for visual inspection only; it distorts geometry.
    vis_svd=__import__('sklearn.decomposition',fromlist=['TruncatedSVD']).TruncatedSVD(n_components=2,random_state=42)
    xy=vis_svd.fit_transform(X_tfidf)
    fig,ax=plt.subplots(figsize=(9,6))
    sc=ax.scatter(xy[:,0],xy[:,1],c=labels,cmap='tab10',s=22,alpha=.75)
    ax.set_title('Offline text clusters (TF-IDF + SVD + KMeans)')
    ax.set_xlabel('SVD component 1'); ax.set_ylabel('SVD component 2')
    fig.colorbar(sc,ax=ax,label='Cluster ID'); fig.tight_layout()
    fig.savefig(ROOT/'outputs'/'01_offline_clusters_2d.png',dpi=160); plt.close(fig)
    print('Embedding shape:',X_reduced.shape)
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
