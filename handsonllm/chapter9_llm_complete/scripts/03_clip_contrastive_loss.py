#!/usr/bin/env python3
"""CLIP-style symmetric contrastive objective on synthetic paired vectors (mechanics only)."""
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def symmetric_clip_loss(image_features,text_features,temperature=0.07):
    image_features=F.normalize(image_features,dim=-1)
    text_features=F.normalize(text_features,dim=-1)
    logits=(image_features @ text_features.T)/temperature
    labels=torch.arange(logits.shape[0],device=logits.device)
    loss_i=F.cross_entropy(logits,labels)
    loss_t=F.cross_entropy(logits.T,labels)
    return (loss_i+loss_t)/2,logits

def main():
    torch.manual_seed(7)
    batch,dim=8,32
    shared=F.normalize(torch.randn(batch,dim),dim=-1)
    image=shared+0.18*torch.randn(batch,dim)
    text=shared+0.18*torch.randn(batch,dim)
    loss,logits=symmetric_clip_loss(image,text,temperature=0.07)
    print('Image feature matrix:',tuple(image.shape))
    print('Text feature matrix:',tuple(text.shape))
    print('Similarity logits:',tuple(logits.shape))
    print('Symmetric contrastive loss:',round(loss.item(),4))
    print('Diagonal entries are matched pairs; off-diagonal entries are mismatched pairs.')
    out=Path(__file__).resolve().parents[1]/'outputs'; out.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(logits.detach().numpy(),cmap='viridis'); ax.set_xlabel('Text index'); ax.set_ylabel('Image index'); ax.set_title('Synthetic image–text similarity logits'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/'03_clip_contrastive_logits.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
