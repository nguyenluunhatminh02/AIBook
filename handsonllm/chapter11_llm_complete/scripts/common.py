from __future__ import annotations
import json, random
from pathlib import Path
from typing import List, Dict, Tuple

LABEL2ID = {"O":0,"B-PER":1,"I-PER":2,"B-ORG":3,"I-ORG":4,"B-LOC":5,"I-LOC":6,"B-MISC":7,"I-MISC":8}
ID2LABEL = {v:k for k,v in LABEL2ID.items()}

def align_word_labels_to_subtokens(word_ids, word_labels, label2id=None):
    """Align word-level BIO labels to subword tokens.

    - Special tokens (word_id=None) receive -100 and are ignored by loss.
    - First subtoken receives the original word label.
    - Continuation subtokens turn B-X into I-X; O and I-X remain unchanged.
    """
    label2id = label2id or LABEL2ID
    id2label = {v:k for k,v in label2id.items()}
    aligned=[]
    previous=None
    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)
        elif word_id != previous:
            aligned.append(int(word_labels[word_id]))
        else:
            tag=id2label[int(word_labels[word_id])]
            if tag.startswith('B-'):
                tag='I-'+tag[2:]
            aligned.append(int(label2id[tag]))
        previous=word_id
    return aligned

class SimpleWordpieceTokenizer:
    """Deterministic toy tokenizer for illustrating word -> subtoken alignment only."""
    def __call__(self, words):
        input_tokens=['[CLS]']; word_ids=[None]
        for i, word in enumerate(words):
            # Deliberately split two illustrative examples to expose alignment behavior.
            if word.lower() == 'maarten': pieces=['Ma','##arte','##n']
            elif word.lower() == 'homer': pieces=['home','##r']
            elif len(word)>10: pieces=[word[:6], '##'+word[6:]]
            else: pieces=[word]
            input_tokens.extend(pieces); word_ids.extend([i]*len(pieces))
        input_tokens.append('[SEP]'); word_ids.append(None)
        return input_tokens, word_ids

def generate_pair_examples(texts: List[str], labels: List[int], max_pairs_per_type=200, seed=42):
    """Create in-class positive and out-class negative sentence pairs (SetFit idea)."""
    rng=random.Random(seed)
    by_label={}
    for text,label in zip(texts,labels): by_label.setdefault(int(label),[]).append(text)
    positives=[]; negatives=[]
    for label, items in by_label.items():
        candidates=[(items[i],items[j]) for i in range(len(items)) for j in range(i+1,len(items))]
        rng.shuffle(candidates); positives.extend(candidates[:max_pairs_per_type])
    labels_sorted=sorted(by_label)
    for i, left_label in enumerate(labels_sorted):
        for right_label in labels_sorted[i+1:]:
            candidates=[(a,b) for a in by_label[left_label] for b in by_label[right_label]]
            rng.shuffle(candidates); negatives.extend(candidates[:max_pairs_per_type])
    return positives, negatives

def read_ner_jsonl(path):
    rows=[]
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip(): rows.append(json.loads(line))
    return rows
