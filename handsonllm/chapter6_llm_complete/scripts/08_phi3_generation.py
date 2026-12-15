"""Optional real text generation with the book's Phi-3-mini example.
Requires requirements-llm.txt, internet for model download, and suitable RAM/VRAM.
"""
from __future__ import annotations
import argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prompt',default='Explain prompt engineering in three concise bullet points.')
    parser.add_argument('--max-new-tokens',type=int,default=120)
    parser.add_argument('--temperature',type=float,default=0.7)
    parser.add_argument('--top-p',type=float,default=0.9)
    parser.add_argument('--top-k',type=int,default=50)
    args=parser.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    except ImportError as exc:
        raise SystemExit('Install requirements-llm.txt first') from exc
    model_id='microsoft/Phi-3-mini-4k-instruct'
    tokenizer=AutoTokenizer.from_pretrained(model_id)
    model=AutoModelForCausalLM.from_pretrained(model_id,device_map='auto',torch_dtype='auto',trust_remote_code=True)
    generator=pipeline('text-generation',model=model,tokenizer=tokenizer,return_full_text=False)
    messages=[{'role':'user','content':args.prompt}]
    output=generator(messages,max_new_tokens=args.max_new_tokens,do_sample=True,
                     temperature=args.temperature,top_p=args.top_p,top_k=args.top_k)
    print(output[0]['generated_text'])
if __name__=='__main__':main()
