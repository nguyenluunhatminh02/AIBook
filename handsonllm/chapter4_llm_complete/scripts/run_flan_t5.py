"""Generative classification with FLAN-T5 (encoder-decoder model)."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chapter4_utils import load_rotten_tomatoes,get_device,parse_sentiment_label,evaluate,print_report,save_metrics


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--max-test",type=int,default=100); ap.add_argument("--model",default="google/flan-t5-small"); args=ap.parse_args()
    try: from transformers import pipeline
    except ImportError as exc: raise SystemExit("Install: pip install -r requirements-llm.txt") from exc
    _,test=load_rotten_tomatoes(max_test=args.max_test or None)
    gen=pipeline("text2text-generation",model=args.model,device=get_device())
    prompt_prefix="Is the following movie review positive or negative? Answer with one word only: "
    preds=[]; ambiguous=[]
    for text in test.text.tolist():
        result=gen(prompt_prefix+text,max_new_tokens=5,do_sample=False)[0]["generated_text"]
        label=parse_sentiment_label(result)
        if label is None:
            ambiguous.append(result)
            # Do not silently convert arbitrary outputs to positive. Mark ambiguous and use a conservative fallback.
            preds.append(0)
        else: preds.append(label)
    print(f"Ambiguous generations: {len(ambiguous)}/{len(preds)}")
    if ambiguous[:5]: print("Examples of ambiguous outputs:",ambiguous[:5])
    print_report(test.label,preds)
    print(save_metrics([evaluate(test.label,preds,"flan_t5_generative")],"flan_t5_metrics.csv"))

if __name__=="__main__": main()
