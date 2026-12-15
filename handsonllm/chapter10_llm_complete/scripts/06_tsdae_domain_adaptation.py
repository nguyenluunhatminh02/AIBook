from pathlib import Path
import random
ROOT=Path(__file__).resolve().parents[1]
random.seed(42)
lines=[x.strip() for x in (ROOT/'data/domain_corpus.txt').read_text().splitlines() if x.strip()]
def corrupt(sentence,drop_rate=0.25):
    words=sentence.split()
    kept=[w for w in words if random.random()>drop_rate]
    if not kept: kept=[random.choice(words)]
    return ' '.join(kept)
rows=[]
for s in lines[:20]: rows.append({'original':s,'corrupted':corrupt(s)})
import pandas as pd
out=pd.DataFrame(rows); out.to_csv(ROOT/'outputs/tsdae_corruption_examples.csv',index=False)
print(out.head(8).to_string(index=False))
print('\nTSDAE concept: corrupt an unlabeled sentence -> encoder + pooling -> sentence vector -> decoder reconstructs original sentence.')
print('The decoder is used during training; after training, the encoder is used to produce embeddings.')
