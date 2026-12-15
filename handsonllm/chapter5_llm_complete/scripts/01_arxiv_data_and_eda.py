"""Chapter 5.1 — inspect a compact offline corpus and optionally load book data."""
import argparse, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from common import load_offline_corpus

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arxiv',action='store_true',help='Load the book dataset from Hugging Face (internet required)')
    parser.add_argument('--max-samples',type=int,default=5000,help='Maximum number of samples to load')
    args=parser.parse_args()
    if args.arxiv:
        from datasets import load_dataset
        ds=load_dataset('maartengr/arxiv_nlp')['train']
        print(ds)
        n=min(args.max_samples,len(ds))
        years=ds['Years'][:n] if 'Years' in ds.column_names else [None]*n
        frame=pd.DataFrame({'title':ds['Titles'][:n],'abstract':ds['Abstracts'][:n],'year':years})
        print(frame.head(3).to_string(index=False))
        print('Rows:',len(frame))
    else:
        df=load_offline_corpus().head(args.max_samples)
        print('Offline synthetic abstracts:',len(df))
        print('\nRows by reference topic (used only for post-hoc evaluation):')
        print(df.synthetic_topic.value_counts())
        print('\nSample abstracts:')
        for i,row in df.head(5).iterrows(): print(f"[{row.synthetic_topic}] {row.text}\n")
        print('Average words:',round(df.text.str.split().str.len().mean(),2))
if __name__=='__main__': main()
