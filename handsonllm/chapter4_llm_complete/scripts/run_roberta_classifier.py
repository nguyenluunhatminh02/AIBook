"""Task-specific sentiment model from the book's Chapter 4.
Downloads cardiffnlp/twitter-roberta-base-sentiment-latest on first use.
"""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chapter4_utils import load_rotten_tomatoes, get_device, evaluate, print_report, save_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=0, help="Limit dataset for a quick smoke test; 0=full split")
    ap.add_argument("--max-test", type=int, default=300, help="Limit test split; 0=full test split")
    ap.add_argument("--model", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    args = ap.parse_args()
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    except ImportError as exc:
        raise SystemExit("Missing optional packages. Run: pip install -r requirements-llm.txt") from exc
    max_train = args.max_train or None; max_test = args.max_test or None
    _, test = load_rotten_tomatoes(max_train=max_train, max_test=max_test)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    device = get_device()
    pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device=device, top_k=None, truncation=True)
    outputs = pipe(test.text.tolist(), batch_size=16)
    # Resolve class names from model configuration, not an assumed output order.
    id2label = {int(k): str(v).lower() for k, v in getattr(model.config, "id2label", {}).items()}
    predictions = []
    for scores in outputs:
        score_by_label = {str(item["label"]).lower(): float(item["score"]) for item in scores}
        def match(label, needles): return any(n in label for n in needles)
        neg = sum(v for k,v in score_by_label.items() if match(k, ["negative", "neg"]))
        pos = sum(v for k,v in score_by_label.items() if match(k, ["positive", "pos"]))
        if neg == 0 and pos == 0:
            # Fall back to model id2label if pipeline labels are generic LABEL_0 etc.
            ordered = sorted(scores, key=lambda x: int(str(x["label"]).split("_")[-1]) if str(x["label"]).startswith("LABEL_") else 999)
            label_map = [id2label.get(i, "") for i in range(len(ordered))]
            for i, item in enumerate(ordered):
                lab = label_map[i]
                if "negative" in lab: neg += float(item["score"])
                elif "positive" in lab: pos += float(item["score"])
        predictions.append(int(pos >= neg))
    print_report(test.label, predictions)
    print(save_metrics([evaluate(test.label, predictions, "task_specific_roberta")], "roberta_metrics.csv"))

if __name__ == "__main__": main()
