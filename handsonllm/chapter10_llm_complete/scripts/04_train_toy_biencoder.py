from pathlib import Path
import sys, json
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ch10_core import train_toy_biencoder, evaluate_similarity, retrieval_recall_at_1

pairs=pd.read_csv(ROOT/'data/nli_pairs.csv')
sts=pd.read_csv(ROOT/'data/sts_pairs.csv')
model,vocab,history=train_toy_biencoder(pairs,sts,epochs=90,batch_size=12,dim=64,device='cpu')
metrics,cos=evaluate_similarity(model,vocab,sts)
recall,_=retrieval_recall_at_1(model,vocab,pairs[pairs.label.eq(0)])
metrics['training_recall_at_1_on_positive_pairs']=recall
history.to_csv(ROOT/'outputs/toy_training_loss.csv',index=False)
pd.DataFrame({'sentence1':sts.sentence1,'sentence2':sts.sentence2,'target':sts.score,'cosine':cos,'relation':sts.relation}).to_csv(ROOT/'outputs/toy_similarity_predictions.csv',index=False)
(ROOT/'outputs/toy_embedding_metrics.json').write_text(json.dumps(metrics,indent=2))
plt.figure(figsize=(8,4)); plt.plot(history.epoch,history.loss); plt.xlabel('Epoch'); plt.ylabel('MNR loss'); plt.title('Tiny bi-encoder training (offline teaching demo)'); plt.tight_layout(); plt.savefig(ROOT/'outputs/01_toy_training_loss.png',dpi=150); plt.close()
print(json.dumps(metrics,indent=2))
print('Vocabulary size:',len(vocab),'Embedding dim:',model.embedding.embedding_dim)
# Save lightweight state for reproducibility
import torch
torch.save({'state_dict':model.state_dict(),'vocab':vocab,'embedding_dim':model.embedding.embedding_dim},ROOT/'outputs/toy_biencoder.pt')
