from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / 'src'))
import numpy as np
import pandas as pd
from chapter2_tools import make_sentence_embedding_demo, sentence_transformer_embeddings
from sklearn.metrics.pairwise import cosine_similarity

def main():
    p=argparse.ArgumentParser(description='Sentence-level embedding demo')
    p.add_argument('--pretrained',action='store_true',help='Download/use all-mpnet-base-v2 (requires sentence-transformers + internet)')
    p.add_argument('--output-dir',default='outputs')
    args=p.parse_args(); root=Path(__file__).resolve().parents[1]
    sentences, vectors, sim, _ = make_sentence_embedding_demo(root/'data')
    label='mean_word2vec_offline'
    if args.pretrained:
        vectors=sentence_transformer_embeddings(sentences)
        sim=cosine_similarity(vectors)
        label='all-mpnet-base-v2'
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(sim,index=sentences,columns=sentences).to_csv(out/f'sentence_similarity_{label}.csv')
    np.save(out/f'sentence_embeddings_{label}.npy',vectors)
    print('Embedding method:',label,'shape:',vectors.shape)
    print(pd.DataFrame(sim.round(3),index=[f'S{i+1}' for i in range(len(sentences))],columns=[f'S{i+1}' for i in range(len(sentences))]))
    print('\nSentences:')
    for i,s in enumerate(sentences,1): print(f'S{i}: {s}')
if __name__=='__main__': main()
