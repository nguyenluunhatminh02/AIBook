from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
import numpy as np
from chapter2_tools import contextualize_text

def main():
    p=argparse.ArgumentParser(description='Extract contextual token embeddings from a pretrained encoder')
    p.add_argument('--model',default='distilbert/distilbert-base-uncased')
    args=p.parse_args()
    texts=[
      'The bank approved the loan after reviewing the application.',
      'We sat on the river bank and watched the water flow.'
    ]
    outputs=contextualize_text(texts,args.model)
    for item in outputs:
        print('\nTEXT:',item['text'])
        for token,vec in zip(item['tokens'],item['vectors']):
            print(f'{token:16s} shape={vec.shape} norm={np.linalg.norm(vec):.3f}')
        print('Token embedding matrix:',item['vectors'].shape)
    print('\nCompare how the token representation for "bank" can depend on context.')
if __name__=='__main__': main()
