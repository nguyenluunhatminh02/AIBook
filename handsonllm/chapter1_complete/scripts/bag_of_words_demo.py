"""Supplementary lab: build a Bag-of-Words matrix for two short sentences."""
from pathlib import Path
import json
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

TEXTS = ["That is a cute dog", "My cat is cute"]

def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.fit_transform(TEXTS)
    vocab = vectorizer.get_feature_names_out().tolist()
    frame = pd.DataFrame(matrix.toarray(), columns=vocab,
                         index=["sentence_1", "sentence_2"])
    print("Vocabulary:", vocab)
    print("Bag-of-Words matrix:")
    print(frame)
    frame.to_csv(out_dir / "bag_of_words_matrix.csv", index_label="sentence")
    (out_dir / "bag_of_words_vocabulary.json").write_text(
        json.dumps({i: word for i, word in enumerate(vocab)}, indent=2),
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
