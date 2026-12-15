"""Chapter 5.5 — inspect cluster documents and representative terms."""
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from common import class_tfidf

def main():
    assignment=ROOT/'outputs'/'offline_cluster_assignments.csv'
    if not assignment.exists():
        from importlib import import_module
        import_module('02_text_clustering_pipeline').main()
    df=pd.read_csv(assignment)
    topics,_,_=class_tfidf(df.text.tolist(),df.cluster.to_numpy(),top_n=12)
    rows=[]
    for cluster,terms in topics.items():
        subset=df[df.cluster==cluster]
        print(f"\nCLUSTER {cluster} | docs={len(subset)}")
        print('Top terms:',', '.join(w for w,_ in terms))
        for txt in subset.text.head(3): print(' -',txt)
        rows.append({'cluster':cluster,'n_documents':len(subset),'top_terms':' | '.join(w for w,_ in terms),
                     'sample_documents':' || '.join(subset.text.head(3))})
    pd.DataFrame(rows).to_csv(ROOT/'outputs'/'cluster_inspection.csv',index=False)
if __name__=='__main__': main()
