from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from chapter4_utils import load_offline_demo, split_demo, evaluate, print_report, save_metrics


def main():
    df = load_offline_demo()
    train, test = split_demo(df)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(train.text, train.label)
    pred = model.predict(test.text)
    print(f"Offline synthetic demo: {len(train)} train / {len(test)} test")
    print_report(test.label, pred)
    metrics = evaluate(test.label, pred, "tfidf_logistic_offline_demo")
    path = save_metrics([metrics], "offline_baseline_metrics.csv")
    out = Path(__file__).resolve().parents[1] / "outputs" / "offline_confusion_matrix.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(test.label, pred, display_labels=["Negative", "Positive"], cmap="Blues")
    plt.title("Synthetic offline demo — TF-IDF + Logistic Regression")
    plt.tight_layout(); plt.savefig(out, dpi=160); plt.close()
    print(f"Saved metrics: {path}\nSaved plot: {out}")
    print("NOTE: this tiny synthetic demo is for code smoke tests, not a book benchmark.")

if __name__ == "__main__": main()
