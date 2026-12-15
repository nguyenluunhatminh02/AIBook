from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs'; out.mkdir(exist_ok=True)
# Figure 1: chunk length distribution
chunks=pd.read_csv(out/'document_chunks.csv')
plt.figure(figsize=(8,4.5)); plt.hist(chunks['word_count'],bins=10); plt.xlabel('Words per chunk'); plt.ylabel('Number of chunks'); plt.title('Chunking experiment: chunk length distribution'); plt.tight_layout(); plt.savefig(out/'01_chunk_length_distribution.png',dpi=150); plt.close()
# Figure 2: ranked systems
metrics=pd.read_csv(out/'retrieval_metrics_summary.csv')
plt.figure(figsize=(8,4.5)); plt.bar(metrics['method'],metrics['MAP@10']); plt.ylim(0,1); plt.ylabel('MAP@10'); plt.title('Offline retrieval comparison on the toy relevance set'); plt.tight_layout(); plt.savefig(out/'02_retrieval_map_comparison.png',dpi=150); plt.close()
# Figure 3: two-stage pipeline
plt.figure(figsize=(10,2.6)); plt.axis('off')
boxes=[('1. First-stage\nretrieval',0.08),('2. Candidate\nshortlist',0.32),('3. Reranker\n(cross-encoder)',0.56),('4. Final ranked\nresults',0.80)]
for label,x in boxes:
    plt.text(x,0.5,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=0.7',fc='#e8f1fb',ec='#4678a8'),fontsize=10)
for x in [0.20,0.44,0.68]: plt.annotate('',xy=(x+0.07,0.5),xytext=(x-0.01,0.5),arrowprops=dict(arrowstyle='->',lw=1.8))
plt.title('Two-stage retrieval and reranking pipeline'); plt.tight_layout(); plt.savefig(out/'03_two_stage_reranking.png',dpi=150); plt.close()
print('Saved three figures in outputs/.')
