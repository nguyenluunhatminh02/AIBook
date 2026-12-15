"""Embedding prototypes and zero-shot text classification via cosine similarity."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from chapter4_utils import load_rotten_tomatoes,evaluate,print_report,save_metrics


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--max-train",type=int,default=0); ap.add_argument("--max-test",type=int,default=0); ap.add_argument("--model",default="sentence-transformers/all-mpnet-base-v2"); args=ap.parse_args()
    try: from sentence_transformers import SentenceTransformer
    except ImportError as exc: raise SystemExit("Install: pip install -r requirements-llm.txt") from exc
    train,test=load_rotten_tomatoes(args.max_train or None,args.max_test or None)
    encoder=SentenceTransformer(args.model)
    train_emb=encoder.encode(train.text.tolist(),batch_size=32,show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True)
    test_emb=encoder.encode(test.text.tolist(),batch_size=32,show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True)
    # Supervised class prototypes: average training embeddings for each observed class.
    prototypes=np.vstack([train_emb[train.label.to_numpy()==label].mean(axis=0) for label in [0,1]])
    pred_proto=cosine_similarity(test_emb,prototypes).argmax(axis=1)
    print("CLASS-CENTROID / PROTOTYPE CLASSIFICATION")
    print_report(test.label,pred_proto)
    # Zero-shot: labels are natural-language descriptions; no task examples are used for the label vectors.
    label_texts=["A negative movie review", "A positive movie review"]
    label_emb=encoder.encode(label_texts,convert_to_numpy=True,normalize_embeddings=True)
    pred_zero=cosine_similarity(test_emb,label_emb).argmax(axis=1)
    print("ZERO-SHOT LABEL-DESCRIPTION CLASSIFICATION")
    print_report(test.label,pred_zero)
    metrics=[evaluate(test.label,pred_proto,"class_centroid_prototypes"),evaluate(test.label,pred_zero,"zero_shot_label_descriptions")]
    print(save_metrics(metrics,"embedding_zero_shot_metrics.csv"))

if __name__=="__main__": main()
