from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multioutput import ClassifierChain
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import load_data, output_dir, plot_digit, save_json


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.4: multilabel and multioutput classification")
    parser.add_argument("--mnist", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=3000)
    args = parser.parse_args()
    X_train, X_test, y_train, y_test, image_shape, dataset_name = load_data(args.mnist, args.max_train_samples)
    y_num_train = y_train.astype(int); y_num_test = y_test.astype(int)

    # Multilabel: each digit has two binary targets (large: 7/8/9, odd: 1/3/5/7/9).
    y_multi = np.c_[y_num_train >= 7, y_num_train % 2 == 1]
    y_multi_test = np.c_[y_num_test >= 7, y_num_test % 2 == 1]
    knn = KNeighborsClassifier(n_neighbors=3, weights="distance")
    knn.fit(X_train, y_multi)
    y_multi_pred = knn.predict(X_test)
    macro_f1 = f1_score(y_multi_test, y_multi_pred, average="macro")
    weighted_f1 = f1_score(y_multi_test, y_multi_pred, average="weighted")

    # ClassifierChain demonstrates dependence between labels, on a manageable subset.
    chain_n = min(1000, len(X_train))
    chain = ClassifierChain(SVC(kernel="linear", C=1), cv=3, random_state=42)
    chain.fit(X_train[:chain_n], y_multi[:chain_n])
    chain_pred = chain.predict(X_test)
    chain_f1 = f1_score(y_multi_test, chain_pred, average="macro")

    # Multioutput image denoising: noisy pixel vector -> clean pixel vector.
    rng = np.random.default_rng(42)
    noise_train = rng.integers(0, 6, size=X_train.shape)
    noise_test = rng.integers(0, 6, size=X_test.shape)
    X_train_noisy = np.clip(X_train + noise_train, 0, 16)
    X_test_noisy = np.clip(X_test + noise_test, 0, 16)
    denoiser = KNeighborsClassifier(n_neighbors=3, weights="distance")
    # Use a moderate subset for an efficient offline run.
    denoise_n = min(1200, len(X_train))
    denoiser.fit(X_train_noisy[:denoise_n], X_train[:denoise_n].astype(int))
    clean_pred = denoiser.predict(X_test_noisy[:min(100, len(X_test_noisy))])
    clean_true = X_test[:len(clean_pred)].astype(int)
    pixel_accuracy = float(np.mean(clean_pred == clean_true))
    mse = float(np.mean((clean_pred - clean_true) ** 2))

    out = output_dir(__file__)
    idx = 0
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
    plot_digit(X_test_noisy[idx], image_shape, axes[0], "Noisy input")
    plot_digit(clean_pred[idx], image_shape, axes[1], "Denoised output")
    plot_digit(clean_true[idx], image_shape, axes[2], "Clean target")
    fig.tight_layout(); fig.savefig(out / "01_multioutput_denoising.png", dpi=160); plt.close(fig)

    metrics = pd.DataFrame([
        {"task": "KNN multilabel", "metric": "macro_f1", "value": macro_f1},
        {"task": "KNN multilabel", "metric": "weighted_f1", "value": weighted_f1},
        {"task": "ClassifierChain SVC", "metric": "macro_f1", "value": chain_f1},
        {"task": "KNN multioutput denoising", "metric": "pixel_accuracy", "value": pixel_accuracy},
        {"task": "KNN multioutput denoising", "metric": "pixel_mse", "value": mse},
    ])
    metrics.to_csv(out / "multilabel_multioutput_metrics.csv", index=False)
    save_json({"dataset": dataset_name, "multilabel_macro_f1": macro_f1, "multilabel_weighted_f1": weighted_f1,
               "classifier_chain_macro_f1": chain_f1, "denoising_pixel_accuracy": pixel_accuracy,
               "denoising_pixel_mse": mse, "denoising_train_samples": denoise_n}, out / "lesson_3_4_results.json")
    print(f"Dataset: {dataset_name}")
    print("KNN multilabel macro/weighted F1:", round(macro_f1, 4), round(weighted_f1, 4))
    print("ClassifierChain macro F1:", round(chain_f1, 4))
    print("Multioutput denoising pixel accuracy / MSE:", round(pixel_accuracy, 4), round(mse, 4))
    print("Outputs:", out)

if __name__ == "__main__": main()
