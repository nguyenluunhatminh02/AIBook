#!/usr/bin/env python3
"""Optional pretrained ViT feature extraction with Hugging Face Transformers."""
from pathlib import Path
import argparse
import torch
from PIL import Image

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image',required=True); p.add_argument('--model',default='google/vit-base-patch16-224'); p.add_argument('--device',default='auto'); args=p.parse_args()
    try:
        from transformers import AutoImageProcessor, ViTModel
    except ImportError as e:
        raise SystemExit('Install optional requirements first: pip install -r requirements-models.txt') from e
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    processor=AutoImageProcessor.from_pretrained(args.model)
    model=ViTModel.from_pretrained(args.model).to(device).eval()
    image=Image.open(args.image).convert('RGB')
    inputs=processor(images=image,return_tensors='pt').to(device)
    with torch.inference_mode(): outputs=model(**inputs)
    hidden=outputs.last_hidden_state
    print('Model:',args.model,'| device:',device)
    print('Input pixel_values:',tuple(inputs['pixel_values'].shape))
    print('Last hidden state:',tuple(hidden.shape))
    print('CLS embedding:',tuple(hidden[:,0].shape))
    print('Patch embeddings:',tuple(hidden[:,1:].shape))
    print('This is pretrained ViT inference; unlike 01_vit_patch_demo.py, these representations come from learned weights.')

if __name__=='__main__': main()
