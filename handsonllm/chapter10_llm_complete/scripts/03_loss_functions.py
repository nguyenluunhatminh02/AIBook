import torch
import torch.nn.functional as F
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ch10_core import mnr_loss, cosine_similarity_loss

# Small fixed batch: rows are paired positives; columns are candidate texts.
a=F.normalize(torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),dim=-1)
b=F.normalize(torch.tensor([[.9,.1,0.],[.1,.9,0.],[0.,.1,.9]]),dim=-1)
loss, logits=mnr_loss(a,b,temperature=0.08)
print('MNR logits:\n',logits)
print('MNR loss:',float(loss))
cos_loss,pred=cosine_similarity_loss(a,b,torch.tensor([.9,.9,.9]))
print('Cosine similarities:',pred.tolist())
print('Cosine MSE loss:',float(cos_loss))
