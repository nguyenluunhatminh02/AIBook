"""Frozen sentence embeddings + trainable LogisticRegression classifier."""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chapter4_utils import load_rotten_tomatoes, evaluate, print_report, save_metrics


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--max-train",type=int,default=0); ap.add_argument("--max-test",type=int,default=0); ap.add_argument("--model",default="sentence-transformers/all-mpnet-base-v2"); args=ap.parse_args()
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc: raise SystemExit("Install: pip install -r requirements-llm.txt") from exc
    train,test=load_rotten_tomatoes(args.max_train or None,args.max_test or None)
    encoder=SentenceTransformer(args.model)
    X_train=encoder.encode(train.text.tolist(),batch_size=32,show_progress_bar=True,convert_to_numpy=True)
    X_test=encoder.encode(test.text.tolist(),batch_size=32,show_progress_bar=True,convert_to_numpy=True)
    clf=LogisticRegression(max_iter=2000,random_state=42)
    clf.fit(X_train,train.label)
    pred=clf.predict(X_test)
    print(f"Embedding shapes: train={X_train.shape}, test={X_test.shape}")
    print_report(test.label,pred)
    print(save_metrics([evaluate(test.label,pred,"sentence_embedding_logistic")],"embedding_classifier_metrics.csv"))

if __name__=="__main__": main()
