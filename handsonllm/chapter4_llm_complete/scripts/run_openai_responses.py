"""Generative classification through the OpenAI Responses API.
Set OPENAI_API_KEY and OPENAI_MODEL in your environment. This script makes paid API calls.
By default only 10 test examples are sent to avoid accidental high usage.
"""
from pathlib import Path
import argparse,os,re,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chapter4_utils import load_rotten_tomatoes,evaluate,print_report,save_metrics


def parse_binary(text: str):
    s=re.sub(r"[^a-z0-9]+"," ",text.lower()).strip()
    first=s.split()[0] if s else ""
    if first in {"1","positive","pos"}: return 1
    if first in {"0","negative","neg"}: return 0
    # Accept a clearly formatted single label anywhere, reject ambiguous text.
    if s in {"positive review","the review is positive"}: return 1
    if s in {"negative review","the review is negative"}: return 0
    return None


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--limit",type=int,default=10,help="Maximum API calls; 0 means full test set (may incur significant cost)"); ap.add_argument("--delay",type=float,default=0.2); args=ap.parse_args()
    api_key=os.getenv("OPENAI_API_KEY"); model=os.getenv("OPENAI_MODEL")
    if not api_key: raise SystemExit("OPENAI_API_KEY is missing. Set it in your shell; do not hardcode secrets.")
    if not model: raise SystemExit("OPENAI_MODEL is missing. Set it to a model available to your API project.")
    try: from openai import OpenAI
    except ImportError as exc: raise SystemExit("Install: pip install -r requirements-openai.txt -r requirements-llm.txt (openai for the API; datasets via load_rotten_tomatoes)") from exc
    _,test=load_rotten_tomatoes(max_test=args.limit or None)
    client=OpenAI(api_key=api_key)
    prompt_template=("Classify the sentiment of this movie review. Reply with exactly one token: 1 for positive, "
                    "0 for negative. Do not add any explanation.\n\nREVIEW:\n")
    preds=[]; raw=[]; ambiguous=[]
    for i,doc in enumerate(test.text.tolist(),start=1):
        response=client.responses.create(model=model,input=prompt_template+doc)
        out=response.output_text.strip(); raw.append(out)
        label=parse_binary(out)
        if label is None:
            ambiguous.append((i,out)); preds.append(0)
        else: preds.append(label)
        if args.delay: time.sleep(args.delay)
    print(f"Model: {model}; API calls: {len(preds)}; ambiguous outputs: {len(ambiguous)}")
    print_report(test.label,preds)
    metrics=evaluate(test.label,preds,"openai_responses_api")
    print(save_metrics([metrics],"openai_responses_metrics.csv"))
    if ambiguous[:5]: print("Ambiguous examples:",ambiguous[:5])

if __name__=="__main__": main()
