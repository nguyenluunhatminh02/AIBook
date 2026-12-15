from pathlib import Path
import json
from common import SimpleWordpieceTokenizer, align_word_labels_to_subtokens, LABEL2ID, read_ner_jsonl
ROOT=Path(__file__).resolve().parents[1]
rows=read_ner_jsonl(ROOT/'data'/'synthetic_ner.jsonl')
tokenizer=SimpleWordpieceTokenizer()
results=[]
for row in rows:
    subtokens, word_ids=tokenizer(row['tokens'])
    word_label_ids=[LABEL2ID[x] for x in row['ner_tags']]
    aligned=align_word_labels_to_subtokens(word_ids,word_label_ids)
    results.append({'words':row['tokens'],'word_labels':row['ner_tags'],'subtokens':subtokens,'word_ids':word_ids,'aligned_labels':[-100 if x==-100 else {v:k for k,v in LABEL2ID.items()}[x] for x in aligned]})
(ROOT/'outputs'/'offline_ner_alignment.json').write_text(json.dumps(results,indent=2))
for r in results[:4]: print('WORDS:',r['words']); print('SUBTOKENS:',r['subtokens']); print('ALIGNED:',r['aligned_labels'],'\n')
