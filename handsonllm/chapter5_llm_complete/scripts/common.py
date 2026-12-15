"""Shared helpers for Chapter 5 labs. Offline demos are deliberately lightweight."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_research_abstracts.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def load_offline_corpus():
    df = pd.read_csv(DATA_PATH)
    if not {"text", "synthetic_topic"}.issubset(df.columns):
        raise ValueError("Dataset must contain text and synthetic_topic columns")
    return df

def fit_offline_pipeline(texts, n_clusters=6, random_state=42):
    """TF-IDF -> TruncatedSVD -> KMeans, a lightweight offline proxy.

    This is NOT the canonical GTE-small + UMAP + HDBSCAN pipeline from the book.
    It is designed so learners can run the concepts without downloading models.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=3000,
                                 stop_words="english", sublinear_tf=True)
    X_tfidf = vectorizer.fit_transform(texts)
    n_components = min(20, max(2, X_tfidf.shape[1] - 1), X_tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    X_reduced = normalize(svd.fit_transform(X_tfidf))
    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    labels = model.fit_predict(X_reduced)
    return vectorizer, X_tfidf, svd, X_reduced, model, labels

def class_tfidf(texts, labels, top_n=10, stop_words="english"):
    """Compact c-TF-IDF-style representation for a group of documents.

    Documents are concatenated by cluster, then class-level term frequency is
    weighted by an inverse class-frequency term. This is an educational
    implementation, not a replacement for BERTopic's optimized c-TF-IDF.
    """
    labels = np.asarray(labels)
    unique = sorted(set(labels.tolist()))
    grouped = [" ".join(np.asarray(texts)[labels == label]) for label in unique]
    cv = CountVectorizer(stop_words=stop_words, ngram_range=(1,2), min_df=1)
    X = cv.fit_transform(grouped).toarray().astype(float)
    row_sum = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    tf = X / row_sum
    avg_class_length = X.sum(axis=1).mean()
    term_frequency = X.sum(axis=0)
    idf = np.log(1.0 + avg_class_length / np.maximum(term_frequency, 1.0))
    weights = tf * idf
    terms = np.array(cv.get_feature_names_out())
    result = {}
    for i, label in enumerate(unique):
        idx = np.argsort(weights[i])[::-1][:top_n]
        result[int(label)] = [(str(terms[j]), float(weights[i,j])) for j in idx if weights[i,j] > 0]
    return result, weights, terms

def evaluate_clusters(labels, reference_labels=None, X=None):
    labels=np.asarray(labels)
    unique=set(labels.tolist())
    result={"n_clusters": int(len(unique - {-1})), "n_outliers": int(np.sum(labels == -1))}
    mask=labels != -1
    if X is not None and mask.sum() > 2 and len(set(labels[mask])) > 1:
        result["silhouette"] = float(silhouette_score(X[mask], labels[mask]))
    if reference_labels is not None:
        result["ari_vs_synthetic_reference"] = float(adjusted_rand_score(reference_labels, labels))
        result["nmi_vs_synthetic_reference"] = float(normalized_mutual_info_score(reference_labels, labels))
    return result
