"""Train a small sentiment-analysis model and persist it for serving.

The dataset is bundled with this file (no network download required), so the
same script runs offline, inside Docker builds, and in CI.

Model: TF-IDF (unigrams + bigrams) -> LogisticRegression (binary: pos/neg).
Artifact: model/sentiment_model.joblib  (+ model/metadata.json)

The saved model is trained on the FULL dataset (all 60 samples) so it
generalises well for the demo. A held-out split is still computed purely for
reporting in metadata.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Bundled training data (small, balanced, intentionally simple).
# ---------------------------------------------------------------------------
POSITIVE = [
    "I absolutely loved this product, best purchase ever!",
    "Great quality and fast shipping, highly recommend it.",
    "The movie was fantastic, wonderful acting and story.",
    "Amazing customer service, they resolved my issue instantly.",
    "This app is intuitive and beautiful, works perfectly.",
    "Delicious food, generous portions, will come back again.",
    "Excellent value for money, exceeded my expectations.",
    "The battery lasts all day, super happy with this phone.",
    "Comfortable, well made and looks even better in person.",
    "Five stars, the update fixed everything and it flies now.",
    "Really enjoyed the book, hard to put down once started.",
    "Friendly staff, clean place, smooth check-in process.",
    "The camera quality is stunning even in low light.",
    "Setup was easy and the docs are clear and helpful.",
    "Perfect gift, my friend was thrilled with it.",
    "Great taste, fresh ingredients, clearly made with care.",
    "Fast delivery and the packaging was spotless.",
    "This course is well structured and the instructor is great.",
    "Works like a charm, zero issues after a month of use.",
    "Impressed by the performance, boots in under ten seconds.",
    "Such a cozy atmosphere, we had a lovely evening.",
    "The support team went above and beyond to help me.",
    "Solid build quality, feels premium in the hand.",
    "I smile every time I use it, truly delightful product.",
    "Reliable, quiet and energy efficient, exactly what I wanted.",
    "Beautiful design with thoughtful little details everywhere.",
    "The hotel room was spotless and the view was breathtaking.",
    "Quick, polite and professional service from start to finish.",
    "Best decision I made this year, totally worth it.",
    "The sound is crisp and the noise cancelling is superb.",
]

NEGATIVE = [
    "Terrible experience, the product broke after two days.",
    "Awful customer support, nobody ever answered my emails.",
    "The movie was boring and far too long, wasted my time.",
    "Never buying from this store again, complete scam.",
    "The app crashes constantly, unusable after the update.",
    "Cold food, slow service, we waited over an hour.",
    "Overpriced garbage, does not do what the ad promises.",
    "Battery drains in two hours, useless for travel.",
    "Poor stitching and the seam ripped the first week.",
    "Buggy release, half the features are broken right now.",
    "Could not finish the book, the writing is painful.",
    "Rude staff, dirty tables and a nightmare check-in.",
    "The camera is blurry and colors look washed out.",
    "Setup failed three times and the docs make no sense.",
    "Terrible gift, arrived damaged and support refused a refund.",
    "Tasteless, reheated, clearly not fresh at all.",
    "Arrived late, box crushed, items missing from the order.",
    "The course is disorganized and the instructor rushes everything.",
    "Crashes daily, lost my work twice, absolutely unreliable.",
    "Extremely slow, takes a minute just to open a menu.",
    "Loud, cramped and the AC never worked properly.",
    "Support ignored me for weeks and closed my ticket blindly.",
    "Flimsy plastic, feels cheap and broke almost immediately.",
    "I regret this purchase, one of the worst products ever.",
    "Noisy, power hungry and overheats within minutes.",
    "Confusing design, buttons in absurd places, frustrating to use.",
    "The room smelled of smoke and the sheets were stained.",
    "Slow, inattentive service and they got our order wrong.",
    "Worst decision I made this year, total waste of money.",
    "Muffled sound and the noise cancelling lets everything through.",
]

LABELS = [1] * len(POSITIVE) + [0] * len(NEGATIVE)  # 1 = positive, 0 = negative


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=20_000,
                    lowercase=True,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    C=100,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )


def train() -> dict:
    texts = POSITIVE + NEGATIVE

    # Held-out split — used ONLY for reporting, not for fitting the saved model.
    X_train, X_test, y_train, y_test = train_test_split(
        texts, LABELS, test_size=0.25, random_state=42, stratify=LABELS
    )
    held_out_accuracy = float(accuracy_score(
        y_test, build_pipeline().fit(X_train, y_train).predict(X_test)
    ))

    # The saved model is trained on ALL data so the demo works reliably.
    pipeline = build_pipeline()
    pipeline.fit(texts, LABELS)

    full_accuracy = float(accuracy_score(LABELS, pipeline.predict(texts)))

    model_dir = Path(os.environ.get("MODEL_DIR", "model"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "sentiment_model.joblib"
    joblib.dump(pipeline, model_path)

    metadata = {
        "model_type": "TfidfVectorizer + LogisticRegression",
        "labels": {"0": "negative", "1": "positive"},
        "training_samples": len(texts),
        "full_accuracy": round(full_accuracy, 4),
        "held_out_accuracy": round(held_out_accuracy, 4),
        "ngram_range": [1, 2],
        "artifact": model_path.name,
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"[train] samples={len(texts)} full_acc={full_accuracy:.4f} held_out_acc={held_out_accuracy:.4f}")
    print(f"[train] saved -> {model_path}")
    return metadata


if __name__ == "__main__":
    train()
