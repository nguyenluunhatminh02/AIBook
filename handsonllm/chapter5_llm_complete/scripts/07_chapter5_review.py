"""Chapter 5 review: reproducible checks and questions."""
import sys,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from common import load_offline_corpus,evaluate_clusters

def main():
    p=ROOT/'outputs'/'offline_cluster_assignments.csv'
    if not p.exists():
        import runpy; runpy.run_path(str(ROOT/'scripts'/'02_text_clustering_pipeline.py'),run_name='__main__')
    df=pd.read_csv(p)
    summary=evaluate_clusters(df.cluster,df.synthetic_topic)
    print('Offline clustering review metrics:')
    print(json.dumps(summary,indent=2))
    questions=[
      'Why use dense semantic embeddings rather than raw bag-of-words for semantic clustering?',
      'What can go wrong if UMAP reduces embeddings too aggressively before clustering?',
      'Why can HDBSCAN label documents as outliers (-1)?',
      'Why should clusters be inspected by reading representative documents?',
      'How does c-TF-IDF differ from global TF-IDF?',
      'How do MMR and KeyBERTInspired improve topic representations?',
      'Why are generated topic labels suggestions rather than ground truth?'
    ]
    (ROOT/'outputs'/'review_questions.json').write_text(json.dumps(questions,indent=2))
    print('\nReview questions:')
    for i,q in enumerate(questions,1): print(f'{i}. {q}')
if __name__=='__main__': main()
