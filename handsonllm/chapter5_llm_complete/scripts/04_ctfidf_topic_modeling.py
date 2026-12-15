"""Chapter 5.6 — class-based TF-IDF topic representation, educational version."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from common import class_tfidf

def main():
    path=ROOT/'outputs'/'offline_cluster_assignments.csv'
    if not path.exists():
        import runpy; runpy.run_path(str(ROOT/'scripts'/'02_text_clustering_pipeline.py'),run_name='__main__')
    df=pd.read_csv(path)
    topics,weights,terms=class_tfidf(df.text.tolist(),df.cluster.to_numpy(),top_n=12)
    rows=[]
    for topic,words in topics.items():
        for rank,(word,score) in enumerate(words,1): rows.append({'topic':topic,'rank':rank,'term':word,'ctfidf_score':score})
    out=pd.DataFrame(rows); out.to_csv(ROOT/'outputs'/'offline_ctfidf_topics.csv',index=False)
    for topic,words in topics.items(): print(f"Topic {topic}: "+', '.join(w for w,_ in words[:8]))
    # Top terms horizontal chart
    selected=out[out['rank']<=8]
    fig,axes=plt.subplots(max(1,len(topics)),1,figsize=(10,2.2*max(1,len(topics))))
    if len(topics)==1: axes=[axes]
    for ax,(topic,grp) in zip(axes,selected.groupby('topic')):
        grp=grp.sort_values('ctfidf_score')
        ax.barh(grp.term,grp.ctfidf_score); ax.set_title(f'Topic {topic}')
    fig.tight_layout(); fig.savefig(ROOT/'outputs'/'02_ctfidf_topic_terms.png',dpi=160); plt.close(fig)
if __name__=='__main__': main()
