from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/nli_pairs.csv')
positive=df[df.label.eq(0)][['premise','hypothesis']].rename(columns={'premise':'anchor','hypothesis':'positive'})
# A deterministic offline teacher proxy: labels pairs by exact topic overlap and lexical overlap.
# This is a teaching stand-in, NOT a trained cross-encoder and NOT the Augmented SBERT result from the book.
all_texts=df[['premise','hypothesis']].drop_duplicates().reset_index(drop=True)
rows=[]
for i in range(0,min(24,len(all_texts)-1),2):
    a=all_texts.loc[i,'premise']; b=all_texts.loc[i+1,'hypothesis']
    ta=set(a.lower().split()); tb=set(b.lower().split())
    jacc=len(ta&tb)/max(1,len(ta|tb))
    pseudo=float(min(1,max(0,jacc*2)))
    rows.append({'sentence1':a,'sentence2':b,'teacher_proxy_score':pseudo,'note':'lexical proxy only'})
silver=pd.DataFrame(rows)
silver.to_csv(ROOT/'outputs/silver_pairs_proxy.csv',index=False)
positive.to_csv(ROOT/'outputs/gold_positive_pairs.csv',index=False)
print('Gold positive pairs:',len(positive),'| Silver proxy pairs:',len(silver))
print('Augmented SBERT workflow: (1) train cross-encoder on gold labels, (2) generate candidate pairs, (3) label with cross-encoder, (4) combine gold+silver, (5) train bi-encoder.')
print('This offline script only prepares the data and demonstrates pseudo-label storage. It does NOT train a cross-encoder.')
