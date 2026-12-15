from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
from ch10_core import build_vocab, encode_text

df = pd.read_csv(ROOT/'data/nli_pairs.csv')
texts = df['premise'].tolist() + df['hypothesis'].tolist()
vocab = build_vocab(texts)
print('Documents:', len(texts), '| Vocabulary:', len(vocab))
print('Example sentence:', texts[0])
print('Token IDs:', encode_text(texts[0], vocab))
print('Key idea: an embedding model maps a variable-length text into one dense vector.')
print('Offline note: this chapter demo uses a tiny mean-pooling encoder, not a pretrained Transformer.')
