#!/usr/bin/env python3
"""Pretrained CLIP zero-shot classification and image/text retrieval."""
from pathlib import Path
import argparse, json
from PIL import Image
import torch

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image-dir',default='data/images'); p.add_argument('--model',default='openai/clip-vit-base-patch32'); p.add_argument('--device',default='auto'); args=p.parse_args()
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as e:
        raise SystemExit('Install optional requirements first: pip install -r requirements-models.txt') from e
    root=Path(__file__).resolve().parents[1]; image_dir=root/args.image_dir
    manifest=json.loads((root/'data/image_manifest.json').read_text())
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    processor=CLIPProcessor.from_pretrained(args.model); model=CLIPModel.from_pretrained(args.model).to(device).eval()
    labels=['a red sports car','a puppy in the snow','a pink flower','snowy mountains beside a lake']
    prompts=[f'a photo of {x}' for x in labels]
    images=[Image.open(image_dir/item['file']).convert('RGB') for item in manifest]
    inputs=processor(text=prompts,images=images,return_tensors='pt',padding=True).to(device)
    with torch.inference_mode():
        outputs=model(**inputs)
        probs=outputs.logits_per_image.softmax(dim=1)
    print('CLIP model:',args.model,'| device:',device)
    for idx,item in enumerate(manifest):
        ranking=torch.argsort(probs[idx],descending=True).tolist()
        print('\n',item['file'])
        for rank in ranking:
            print(f"  {labels[rank]:35s} {probs[idx,rank].item():.4f}")
    print('\nThese scores are CLIP similarities normalized over this candidate label set, not calibrated real-world probabilities.')

if __name__=='__main__': main()
