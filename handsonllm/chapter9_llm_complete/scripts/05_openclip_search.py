#!/usr/bin/env python3
"""Optional OpenCLIP image-to-text / text-to-image similarity demo."""
from pathlib import Path
import argparse, json
from PIL import Image
import torch

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image-dir',default='data/images'); p.add_argument('--model',default='ViT-B-32'); p.add_argument('--pretrained',default='openai'); args=p.parse_args()
    try: import open_clip
    except ImportError as e: raise SystemExit('Install with: pip install -r requirements-openclip.txt') from e
    root=Path(__file__).resolve().parents[1]; image_dir=root/args.image_dir
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,_,preprocess=open_clip.create_model_and_transforms(args.model,pretrained=args.pretrained)
    tokenizer=open_clip.get_tokenizer(args.model); model=model.to(device).eval()
    manifest=json.loads((root/'data/image_manifest.json').read_text())
    images=torch.stack([preprocess(Image.open(image_dir/x['file']).convert('RGB')) for x in manifest]).to(device)
    labels=['a red sports car','a puppy playing in snow','a pink flower','snowy mountains and a blue lake']
    tokens=tokenizer(labels).to(device)
    with torch.inference_mode():
        image_features=model.encode_image(images); text_features=model.encode_text(tokens)
        image_features=torch.nn.functional.normalize(image_features,dim=-1)
        text_features=torch.nn.functional.normalize(text_features,dim=-1)
        scores=image_features @ text_features.T
    for i,x in enumerate(manifest):
        best=int(scores[i].argmax())
        print(f"{x['file']}: {labels[best]} (cosine={scores[i,best].item():.3f})")

if __name__=='__main__': main()
