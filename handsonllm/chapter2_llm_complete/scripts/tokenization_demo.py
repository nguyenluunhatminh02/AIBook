from __future__ import annotations
import argparse, sys, json
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / 'src'))
import pandas as pd
from chapter2_tools import whitespace_tokens, regex_tokens, utf8_byte_tokens, compare_hf_tokenizers

TEXT = "Café AI: tokenization turns words, punctuation, and emojis 😊 into tokens."

def main():
    p=argparse.ArgumentParser(description='Chapter 2 tokenization comparison')
    p.add_argument('--hf', action='store_true', help='Compare actual pretrained Hugging Face tokenizers (downloads tokenizer files)')
    p.add_argument('--text', default=TEXT)
    p.add_argument('--output-dir', default='outputs')
    p.add_argument('--models', nargs='*', default=['bert-base-uncased','bert-base-cased','gpt2','microsoft/Phi-3-mini-4k-instruct'], help='Hugging Face tokenizer IDs for optional comparison')
    args=p.parse_args(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    report={
      'text':args.text,
      'whitespace_tokens':whitespace_tokens(args.text),
      'regex_baseline_tokens':regex_tokens(args.text),
      'utf8_byte_tokens':utf8_byte_tokens(args.text),
      'note':'Regex/whitespace are teaching baselines, not BPE/WordPiece tokenizers.'
    }
    (out/'tokenization_demo.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Input:',args.text)
    for k in ['whitespace_tokens','regex_baseline_tokens','utf8_byte_tokens']:
        print(f'\n{k} ({len(report[k])}):\n',report[k])
    if args.hf:
        df=compare_hf_tokenizers(args.text,args.models)
        safe=df[['model_id','token_count_including_special','tokens','input_ids']].copy()
        safe.to_json(out/'hf_tokenizer_comparison.json',orient='records',force_ascii=False,indent=2)
        for row in safe.to_dict('records'):
            print('\n',row['model_id'],row['token_count_including_special'],row['tokens'])
    print('\nSaved to',out.resolve())
if __name__=='__main__': main()
