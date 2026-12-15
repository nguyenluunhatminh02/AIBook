from pathlib import Path
import random, json
ROOT=Path(__file__).resolve().parents[1]
texts=(ROOT/'data'/'domain_corpus.txt').read_text(encoding='utf-8').splitlines()
rng=random.Random(42); prob=.15
examples=[]
for sentence in texts[:12]:
    tokens=sentence.split(); masked=[]; targets=[]
    for token in tokens:
        if rng.random()<prob:
            masked.append('[MASK]'); targets.append(token)
        else: masked.append(token)
    if '[MASK]' not in masked:
        idx=rng.randrange(len(tokens)); masked[idx]='[MASK]'; targets=[tokens[idx]]
    examples.append({'original':sentence,'masked':' '.join(masked),'targets':targets})
result={'mlm_probability':prob,'examples':examples,'note':'Mechanics-only illustration; no pretrained BERT weights are updated.'}
(ROOT/'outputs'/'offline_mlm_examples.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result['examples'][:5],indent=2))
