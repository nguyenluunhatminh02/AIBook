#!/usr/bin/env python3
"""Optional BLIP-2 image captioning, following the book's image-to-text use case."""
import argparse
from PIL import Image
import torch

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image',required=True); p.add_argument('--model',default='Salesforce/blip2-opt-2.7b'); p.add_argument('--max-new-tokens',type=int,default=40); p.add_argument('--device-map',default='auto'); args=p.parse_args()
    try: from transformers import Blip2Processor, Blip2ForConditionalGeneration
    except ImportError as e: raise SystemExit('Install optional requirements: pip install -r requirements-models.txt') from e
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    processor=Blip2Processor.from_pretrained(args.model)
    model=Blip2ForConditionalGeneration.from_pretrained(args.model,torch_dtype=dtype,device_map=args.device_map)
    image=Image.open(args.image).convert('RGB')
    inputs=processor(images=image,return_tensors='pt')
    # For device_map=auto the model may be sharded; use its first parameter's device for inputs.
    device=next(model.parameters()).device
    inputs={k:(v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k,v in inputs.items()}
    with torch.inference_mode(): generated=model.generate(**inputs,max_new_tokens=args.max_new_tokens)
    print(processor.batch_decode(generated,skip_special_tokens=True)[0].strip())

if __name__=='__main__': main()
