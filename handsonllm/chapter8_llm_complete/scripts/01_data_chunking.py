from pathlib import Path
import sys, csv
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from chapter8.data import DOCUMENTS
from chapter8.retrieval import chunk_text

out = ROOT / 'outputs'; out.mkdir(exist_ok=True)
rows=[]
for doc in DOCUMENTS:
    chunks=chunk_text(doc['text'], chunk_size=22, overlap=5)
    for i, chunk in enumerate(chunks):
        rows.append({'document_id':doc['id'],'chunk_id':f"{doc['id']}_C{i+1}",'chunk_index':i,'text':chunk,'word_count':len(chunk.split())})
with (out/'document_chunks.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(f"Documents: {len(DOCUMENTS)} | chunks: {len(rows)}")
print('Saved outputs/document_chunks.csv')
