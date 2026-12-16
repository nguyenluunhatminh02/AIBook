from __future__ import annotations
import argparse, sys, re, email
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import shift
from sklearn.datasets import fetch_openml, load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import output_dir, save_json


def load_digits_data(mnist=False):
    if mnist:
        ds = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = np.asarray(ds.data, dtype=np.float32); y = np.asarray(ds.target).astype(str)
        return X[:60000], X[60000:], y[:60000], y[60000:], (28, 28)
    ds = load_digits()
    X = ds.data.astype(np.float32); y = ds.target.astype(str)
    return (*train_test_split(X, y, test_size=.25, random_state=42, stratify=y), (8, 8))


def exercise_knn(mnist=False, quick=False):
    """Exercise 1: KNN trên MNIST.

    Problem: Phân loại 10 class chữ số (0-9) từ ảnh 28x28 (hoặc 8x8 với load_digits).
    KNN chọn k neighbor gần nhất theo distance và vote majority — bài toán
    phân loại có nhãn, dữ liệu nhỏ/trung bình, không cần train "mạng".

    Expected output: KNN với k=3/4, weights="distance" đạt ~98.4% accuracy trên
    MNIST đầy đủ (khớp số trong interactive_lesson_3_5.html) và ~0.97 trên
    load_digits offline. Chạy `python lesson_3_5_chapter_exercises.py --quick`
    rồi đối chiếu số thực tế in ra — đừng tin số viết tay.

    Debug question: Nếu bỏ weights="distance" (chuyển về uniform), accuracy thay
    đổi bao nhiêu? Tại sao distance weighting tốt hơn?

    Trade-off: k nhỏ -> overfit (nhạy với nhiễu/cạnh tranh giữa lớp kề);
    k lớn -> underfit (ranh giới quyết định bị làm mờ).

    Engineering: KNN chậm ở inference (phải tính distance với toàn bộ train
    set). Production: dùng KD-tree hoặc ball-tree để tăng tốc tra cứu.
    """
    X_train, X_test, y_train, y_test, _ = load_digits_data(mnist)
    if quick:
        X_train, y_train = X_train[:min(5000, len(X_train))], y_train[:min(5000, len(y_train))]
    grid = GridSearchCV(KNeighborsClassifier(),
        {"n_neighbors": [3, 4, 5], "weights": ["uniform", "distance"]},
        cv=3, scoring="accuracy", n_jobs=1)
    grid.fit(X_train, y_train)
    pred = grid.predict(X_test)
    return {"best_params": grid.best_params_, "best_cv_accuracy": grid.best_score_,
            "test_accuracy": accuracy_score(y_test, pred), "train_samples": len(X_train), "test_samples": len(X_test)}


def exercise_augmentation(mnist=False, quick=False):
    """Exercise 2: Data augmentation bằng shift.

    Problem: Model overfit / kém generalize khi train data ít. Augmentation
    nhân dữ liệu bằng cách dịch chuyển (shift) ảnh 1 pixel theo 4 hướng, giữ
    nguyên nhãn — tăng quy mô train set mà không cần thu thập dữ liệu mới.

    Expected output: base accuracy ≈ 0.95–0.97, augmented accuracy ≈ 0.97
    (tăng khoảng 2%) trên MNIST/load_digits với KNN k=4 distance. Số thực tế
    được in ra ở cuối hàm — chạy `python lesson_3_5_chapter_exercises.py --quick`
    và đối chiếu, đừng bịa số.

    Debug question: Tại sao chỉ augment train set, không augment test set?
    (Gợi ý: data leakage — nếu augment cả test set, điểm đo sẽ không còn
    phản ánh dữ liệu chưa thấy).

    Visual: plot 3 ảnh gốc vs 3 ảnh đã shift cạnh nhau, lưu
    outputs/03_augmentation_example.png. Shift tạo mẫu mới mà nhãn không đổi —
    model học được tính bất vị trí (position invariance).

    Trade-off / Engineering: shift 1 pixel rẻ và an toàn; augment quá mạnh
    (xoay lớn, méo) có thể tạo mẫu sai nhãn. Production dùng augmentation để
    tăng robustness với biến đổi nhỏ (camera angle, lighting).
    """
    X_train, X_test, y_train, y_test, shape = load_digits_data(mnist)
    if quick:
        X_train, y_train = X_train[:min(4000, len(X_train))], y_train[:min(4000, len(y_train))]
    base = KNeighborsClassifier(n_neighbors=4, weights="distance")
    base.fit(X_train, y_train)
    base_acc = accuracy_score(y_test, base.predict(X_test))
    images = X_train.reshape(-1, *shape)
    augmented = [X_train]
    labels = [y_train]
    for delta in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        moved = np.asarray([shift(img, delta, cval=0, order=0, mode="constant") for img in images])
        augmented.append(moved.reshape(len(moved), -1)); labels.append(y_train)
    X_aug = np.vstack(augmented); y_aug = np.concatenate(labels)
    model = KNeighborsClassifier(n_neighbors=4, weights="distance")
    model.fit(X_aug, y_aug)
    aug_acc = accuracy_score(y_test, model.predict(X_test))
    # Visual (Stage 3): shift tao mau moi ma nhan khong doi — model hoc duoc
    # tinh bat vi tri, nhung KHONG duoc augment test set (data leakage).
    try:
        fig, axes = plt.subplots(2, 3, figsize=(9, 6))
        for col in range(3):
            axes[0, col].imshow(images[col], cmap="gray")
            axes[0, col].set_title(f"Original #{col}")
            axes[1, col].imshow(
                np.asarray(shift(images[col], (0, 1), cval=0, order=0, mode="constant")),
                cmap="gray",
            )
            axes[1, col].set_title(f"Shifted +1px #{col}")
            axes[0, col].axis("off"); axes[1, col].axis("off")
        fig.suptitle("Exercise 2: original vs shift-augmented images")
        fig.tight_layout()
        out = output_dir(__file__)
        fig.savefig(out / "03_augmentation_example.png", dpi=150)
        plt.close(fig)
        print(f"Saved augmentation example plot to {out / '03_augmentation_example.png'}")
    except Exception as exc:  # visualization must not break the exercise
        print(f"(plot skipped: {exc})")
    print(f"Expected base ~0.95-0.97, actual base={base_acc:.4f}; "
          f"expected augmented ~0.97 (+~2%), actual augmented={aug_acc:.4f}")
    return {"baseline_test_accuracy": base_acc, "augmented_test_accuracy": aug_acc,
            "augmented_train_samples": len(X_aug), "original_train_samples": len(X_train)}


def exercise_titanic(data_dir: Path):
    """Exercise 3: Titanic survival prediction.

    Problem: Binary classification — dự đoán hành khách sống/chết từ features
    mixed numeric/categorical (age, class, fare, sex...). Dữ liệu có missing
    value; đại diện cho bài toán tabular kinh điển với data leakage tiềm tàng
    (fit scaler trên toàn bộ dữ liệu trước khi split sẽ làm rò rỉ thông tin).

    Expected output: accuracy ≈ 0.80 (LogisticRegression với ColumnTransformer,
    random_state=42). Chạy `python lesson_3_5_chapter_exercises.py --titanic-dir <dir>`
    rồi đối chiếu số thực tế — đừng tin số viết tay.

    Debug question: Nếu bỏ OneHotEncoder (chỉ dùng LabelEncoder cho categorical)
    hoặc fit scaler/imputer trên toàn bộ data trước khi split, accuracy/leakage
    biểu hiện ở đâu?

    Visual: confusion matrix + feature importance bar chart, lưu
    outputs/03_titanic_confusion_matrix.png và 03_titanic_feature_importance.png.

    Trade-off: LogisticRegression đơn giản, interpretable; thêm feature
    engineering (FamilySize, Title) có thể tăng điểm nhưng phức tạp hơn.

    Engineering: Pipeline tự động đảm bảo thứ tự fit/transform, tránh data
    leakage giữa train/val.
    """
    train_path = data_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Expected {train_path}. Put Kaggle/tarball train.csv in --titanic-dir")
    df = pd.read_csv(train_path)
    if "Survived" not in df: raise ValueError("train.csv must contain the 'Survived' target column")
    y = df["Survived"].astype(int)
    X = df.drop(columns=["Survived"])
    # Remove high-cardinality/free-text identifiers that are not useful in this baseline.
    X = X.drop(columns=[c for c in ["Name", "Ticket", "Cabin"] if c in X], errors="ignore")
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical))
    pre = ColumnTransformer(transformers)
    model = Pipeline([("preprocess", pre), ("classifier", LogisticRegression(max_iter=2000, random_state=42))])
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    model.fit(X_tr, y_tr); pred = model.predict(X_val)
    acc = accuracy_score(y_val, pred)
    # Visual: confusion matrix + feature importance (logistic regression coefs).
    try:
        out = output_dir(__file__)
        cm = confusion_matrix(y_val, pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Died", "Survived"])
        ax.set_yticks([0, 1], labels=["Died", "Survived"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Titanic confusion matrix (val acc={acc:.3f})")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "03_titanic_confusion_matrix.png", dpi=150)
        plt.close(fig)

        # Feature importance: |coef| summed per original feature group.
        clf = model.named_steps["classifier"]
        ohe = None
        pre_fit = model.named_steps["preprocess"]
        importances = {}
        for (name, trans, cols) in pre_fit.transformers_:
            if name == "num":
                for c, v in zip(cols, np.abs(clf.coef_[0][:len(cols)])):
                    importances[c] = float(v)
            elif name == "cat":
                ohe_cols = list(trans.named_steps["onehotencoder"].get_feature_names_out(cols)) if hasattr(trans.named_steps["onehotencoder"], "get_feature_names_out") else []
                offset = len(numeric)
                coef_slice = clf.coef_[0][offset:offset + len(ohe_cols)]
                for full_name, v in zip(ohe_cols, coef_slice):
                    base = full_name.split("_")[0] if "_" in full_name else full_name
                    importances[base] = importances.get(base, 0.0) + float(abs(v))
                offset += len(ohe_cols)
        if importances:
            names = sorted(importances, key=importances.get, reverse=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(names[::-1], [importances[n] for n in names[::-1]], color="#1f77b4")
            ax.set_xlabel("|coefficient| (feature importance)")
            ax.set_title("Titanic feature importance (LogisticRegression)")
            fig.tight_layout()
            fig.savefig(out / "03_titanic_feature_importance.png", dpi=150)
            plt.close(fig)
        print(f"Saved Titanic plots to {out}")
    except Exception as exc:  # visualization must not break the exercise
        print(f"(plot skipped: {exc})")
    print(f"Expected ~0.80 validation accuracy, actual={acc:.4f}")
    return {"validation_accuracy": acc, "validation_report": classification_report(y_val, pred, output_dict=True),
            "features": list(X.columns), "rows": len(df)}


def exercise_spam(data_dir: Path):
    """Exercise 4: Spam email classification.

    Problem: Binary classification — phân loại email spam/ham từ nội dung text.
    Pipeline: TF-IDF vectorize (loại stop words, giới hạn max_features) rồi
    MultinomialNB. Dữ liệu thường imbalance nên accuracy không phải chỉ số duy nhất.

    Expected output: accuracy ≈ 0.95 (MultinomialNB với TF-IDF stop_words="english",
    max_features=50000); các tập SpamAssassin hay thấy ~0.9x. Chạy
    `python lesson_3_5_chapter_exercises.py --spam-dir <dir>` rồi đối chiếu số
    thực tế — đừng tin số viết tay.

    Debug question: Nếu bỏ stop_words="english" trong TfidfVectorizer, accuracy
    thay đổi thế nào? (stop words thường mang ít thông tin phân loại nhưng tăng
    chiều và nhiễu cho Naive Bayes)

    Visual: precision/recall bar chart từ classification_report (nhìn theo từng
    lớp, không chỉ accuracy) và top spam words theo log-probability.

    Trade-off: max_features cao -> chính xác hơn nhưng nặng memory; NB giả định
    độc lập giữa các từ (bag-of-words) — nhanh, hoạt động tốt với dữ liệu nhỏ.

    Engineering: Production cần xử lý encoding (latin-1, utf-8), HTML parsing,
    và cân nhắc imbalance (class_weight / ngưỡng quyết định).
    """
    # Expected structure: spam_dir/ham/*.eml|*.txt and spam_dir/spam/*.eml|*.txt
    texts, labels = [], []
    for label in ("ham", "spam"):
        folder = data_dir / label
        if not folder.exists(): continue
        for path in folder.rglob("*"):
            if path.is_file():
                raw = path.read_text(encoding="latin-1", errors="ignore")
                msg = email.message_from_string(raw)
                body = msg.get_payload(decode=False)
                if isinstance(body, list):
                    body = " ".join(str(part.get_payload()) for part in body)
                texts.append(str(body if body is not None else raw)); labels.append(label)
    if len(set(labels)) < 2 or min(labels.count("ham"), labels.count("spam")) < 2:
        raise ValueError("Need at least 2 files in each folder: spam_dir/ham and spam_dir/spam")
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=.25, random_state=42, stratify=labels)
    model = Pipeline([("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", stop_words="english", max_features=50000)),
                      ("classifier", MultinomialNB())])
    model.fit(X_tr, y_tr); pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    # Visual: precision/recall per class + top spam words.
    try:
        out = output_dir(__file__)
        report = classification_report(y_te, pred, output_dict=True)
        classes = [c for c in ("ham", "spam") if c in report]
        if classes:
            x = np.arange(len(classes)); width = 0.35
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.bar(x - width / 2, [report[c]["precision"] for c in classes], width, label="Precision", color="#1f77b4")
            ax.bar(x + width / 2, [report[c]["recall"] for c in classes], width, label="Recall", color="#ff7f0e")
            ax.set_xticks(x, labels=classes)
            ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
            ax.set_title(f"Spam classification precision/recall (acc={acc:.3f})")
            ax.legend(); ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / "03_spam_precision_recall.png", dpi=150)
            plt.close(fig)

        vec = model.named_steps["tfidf"]; nb = model.named_steps["classifier"]
        if hasattr(nb, "feature_log_prob_") and len(nb.classes_) >= 2:
            # Positive class = last class alphabetically ('spam' > 'ham').
            spam_idx = list(nb.classes_).index("spam") if "spam" in nb.classes_ else len(nb.classes_) - 1
            top_idx = np.argsort(nb.feature_log_prob_[spam_idx])[-10:][::-1]
            vocab = np.array(vec.get_feature_names_out())
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(vocab[top_idx][::-1], nb.feature_log_prob_[spam_idx][top_idx][::-1], color="#d62728")
            ax.set_xlabel("log P(word | spam)")
            ax.set_title("Top 10 spam words (MultinomialNB)")
            fig.tight_layout()
            fig.savefig(out / "03_spam_top_words.png", dpi=150)
            plt.close(fig)
        print(f"Saved spam plots to {out}")
    except Exception as exc:  # visualization must not break the exercise
        print(f"(plot skipped: {exc})")
    print(f"Expected ~0.95 test accuracy, actual={acc:.4f}")
    return {"test_accuracy": acc, "test_report": classification_report(y_te, pred, output_dict=True),
            "train_emails": len(X_tr), "test_emails": len(X_te)}


def plot_exercise_comparison(results):
    """Plot comparison bar chart cho 4 exercises."""
    exercises = ["KNN", "Augmentation", "Titanic", "Spam"]
    accuracies = [
        results.get("exercise_1_mnist_knn", results.get("exercise_1_digits_preview", {})).get("test_accuracy", 0),
        results.get("exercise_2_mnist_augmentation", results.get("exercise_2_digits_preview", {})).get("augmented_test_accuracy", 0),
        results.get("exercise_3_titanic", {}).get("validation_accuracy", 0),
        results.get("exercise_4_spam", {}).get("test_accuracy", 0),
    ]
    if not any(accuracies):
        print("No exercise accuracies to plot yet — skipping comparison chart.")
        return
    plt.figure(figsize=(10, 6))
    plt.bar(exercises, accuracies, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    plt.xlabel("Exercise"); plt.ylabel("Accuracy"); plt.title("Chapter 3 Exercises - Accuracy Comparison")
    plt.ylim(0, 1); plt.grid(axis="y", alpha=0.3)
    for i, v in enumerate(accuracies):
        if v:
            plt.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    plt.tight_layout()
    out = output_dir(__file__)
    plt.savefig(out / "chapter3_exercises_comparison.png", dpi=150)
    plt.close()
    print(f"Saved comparison chart to {out / 'chapter3_exercises_comparison.png'}")


def main():
    parser = argparse.ArgumentParser(description="Chapter 3 exercises: MNIST KNN/data augmentation, Titanic, spam")
    parser.add_argument("--mnist-knn", action="store_true", help="Exercise 1: tune KNN on full MNIST; network required, can be slow")
    parser.add_argument("--mnist-augment", action="store_true", help="Exercise 2: shift-augment full MNIST; network required, can be expensive")
    parser.add_argument("--quick", action="store_true", help="Use smaller subsets for code smoke tests")
    parser.add_argument("--titanic-dir", type=Path, help="Directory containing train.csv")
    parser.add_argument("--spam-dir", type=Path, help="Directory containing ham/ and spam/ folders")
    args = parser.parse_args()
    results = {}
    out = output_dir(__file__)
    if args.mnist_knn:
        print("Running Exercise 1 (MNIST KNN grid search)...")
        results["exercise_1_mnist_knn"] = exercise_knn(mnist=True, quick=args.quick)
    if args.mnist_augment:
        print("Running Exercise 2 (MNIST shift augmentation)...")
        results["exercise_2_mnist_augmentation"] = exercise_augmentation(mnist=True, quick=args.quick)
    if args.titanic_dir:
        print("Running Exercise 3 (Titanic)...")
        results["exercise_3_titanic"] = exercise_titanic(args.titanic_dir)
    if args.spam_dir:
        print("Running Exercise 4 (SpamAssassin-style folders)...")
        results["exercise_4_spam"] = exercise_spam(args.spam_dir)
    if not any([args.mnist_knn, args.mnist_augment, args.titanic_dir, args.spam_dir]):
        print("No external-data exercise selected. Running offline digits preview for Exercises 1–2.")
        results["exercise_1_digits_preview"] = exercise_knn(mnist=False, quick=True)
        results["exercise_2_digits_preview"] = exercise_augmentation(mnist=False, quick=True)
    plot_exercise_comparison(results)
    save_json(results, out / "chapter3_exercise_results.json")
    print(results)
    # ---------------------------------------------------------------------
    # Socratic questions + Knowledge Map (Chapter 3: từ dữ liệu tới mô hình)
    # ---------------------------------------------------------------------
    # SOCRATIC QUESTIONS:
    # 1. Exercise 1 (KNN): Vì sao weights="distance" thường tốt hơn uniform?
    #    Khi nào k nhỏ overfit và k lớn underfit? (Kết nối: distance metric,
    #    siêu tham số k, bias-variance).
    # 2. Exercise 2 (Augmentation): Vì sao chỉ augment train set, không augment
    #    test set? Nếu augment cả test set thì điểm accuracy còn đo được gì?
    #    (Kết nối: data leakage, train/test split, generalization).
    # 3. Exercise 3 (Titanic): Nếu fit StandardScaler trên TOÀN BỘ dữ liệu
    #    trước khi split, rò rỉ (leakage) xảy ra ở đâu? Vì sao Pipeline với
    #    ColumnTransformer giải quyết được? (Kết nối: preprocessing, imputation,
    #    encoding categorical).
    # 4. Exercise 4 (Spam): Với dữ liệu imbalance (spam ít hơn ham), accuracy
    #    có đủ không? Vì sao xem precision/recall theo lớp? (Kết nối: TF-IDF,
    #    bag-of-words, Naive Bayes, evaluation metrics).
    # 5. Tổng hợp: Cả 4 exercise đều có cùng một "khuôn" — split dữ liệu ->
    #    fit preprocessing trên train -> transform -> train model -> evaluate
    #    trên held-out. Vì sao thứ tự này bắt buộc?
    #
    # KNOWLEDGE MAP (4 exercises -> bài học Chapter 3):
    #   Exercise 1 (KNN)          -> 3.1 features/labels & distance;
    #                                3.2 supervised learning & train/test split;
    #                                3.5 hyperparameter tuning (k, weights).
    #   Exercise 2 (Augmentation) -> 3.2 generalization vs overfitting;
    #                                3.3 data quality & leakage (augment train only);
    #                                3.5 validation (so sánh base vs augmented).
    #   Exercise 3 (Titanic)      -> 3.3 preprocessing (impute/scale/one-hot);
    #                                3.4 feature engineering & pipelines;
    #                                3.2 stratified split; evaluation metrics.
    #   Exercise 4 (Spam)         -> 3.1 text as features (TF-IDF/bag-of-words);
    #                                3.2 naive Bayes cho text;
    #                                3.5 metrics (precision/recall với imbalance).
    # ---------------------------------------------------------------------

if __name__ == "__main__": main()
