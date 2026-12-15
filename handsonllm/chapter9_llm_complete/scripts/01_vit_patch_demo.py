#!/usr/bin/env python3
"""Offline ViT mechanics demo. Uses random weights; it is NOT a pretrained image model."""
from pathlib import Path
import argparse
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def patchify(image, patch_size=16):
    arr = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    patches = torch.nn.functional.unfold(x, kernel_size=patch_size, stride=patch_size)
    # [batch, channels*patch_area, number_of_patches] -> [batch, number_of_patches, flattened_patch]
    return x, patches.transpose(1, 2)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image',default='data/images/puppy_snow.png'); p.add_argument('--patch-size',type=int,default=16); args=p.parse_args()
    image=Image.open(ROOT/args.image).convert('RGB')
    x,patches=patchify(image,args.patch_size)
    n=patches.shape[1]; in_dim=patches.shape[-1]; embed_dim=192
    torch.manual_seed(42)
    projection=torch.nn.Linear(in_dim,embed_dim)
    patch_embeddings=projection(patches)
    cls=torch.zeros(1,1,embed_dim)
    tokens=torch.cat([cls,patch_embeddings],dim=1)
    pos=torch.nn.Parameter(torch.zeros(1,tokens.shape[1],embed_dim))
    encoded_input=tokens+pos
    print('Image tensor:',tuple(x.shape))
    print('Patch grid:',int(224/args.patch_size),'x',int(224/args.patch_size))
    print('Patch count:',n)
    print('Flattened patch dimension:',in_dim)
    print('Patch embedding shape:',tuple(patch_embeddings.shape))
    print('CLS + patch token sequence:',tuple(encoded_input.shape))
    print('NOTE: projection and positional embeddings are randomly initialized; outputs have no learned visual semantics.')
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].imshow(image); axs[0].set_title('Input image'); axs[0].axis('off')
    axs[1].imshow(image.resize((224,224)))
    ps=args.patch_size
    for v in range(0,225,ps): axs[1].axhline(v,color='white',lw=.6,alpha=.8); axs[1].axvline(v,color='white',lw=.6,alpha=.8)
    axs[1].set_title(f'Patch partition ({224//ps} × {224//ps})'); axs[1].axis('off')
    fig.tight_layout(); fig.savefig(out/'01_vit_patch_partition.png',dpi=160); plt.close(fig)

if __name__=='__main__': main()
