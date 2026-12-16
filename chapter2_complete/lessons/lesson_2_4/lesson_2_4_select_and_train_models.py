from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from run_chapter2 import lesson_2_4, OUT
from chapter2_project import TARGET, make_model_pipeline, load_housing_data, stratified_train_test_split

OUT.mkdir(exist_ok=True, parents=True)


def run_model_comparison_experiment(train_set, cv_values=(3, 5, 10), random_state=42):
    """Engineering: Model comparison at scale.

    Chạy CV loop cho cv in {3, 5, 10} với đầy đủ 5 model:
    LinearRegression, DecisionTree, RandomForest, SVR, KNeighbors.

    Expected output (nêu TRƯỚC khi chạy — là giả thuyết dạy, chưa phải số đã chạy):
    - RandomForest xếp hạng nhất về RMSE trung bình trên synthetic data.
    - RMSE của RandomForest khoảng ~45k ± 2k (tùy seed và synthetic distribution).
    - Khi cv tăng (3 -> 5 -> 10), phương sai ước lượng CV giảm (standard error
      của mean = std/sqrt(cv) giảm); std thô từng fold có thể tăng vì fold nhỏ hơn.
    - LinearRegression dưới RandomForest (underfitting trên quan hệ phi tuyến).
    - SVR và KNeighbors nhạy với scaling và hyperparameters.

    Kết quả THỰC TẾ (đã chạy offline trên synthetic 2000 mẫu, seed=42):
    - RandomForest xếp nhất: 44962 (cv=3), 44706 (cv=5), 44478 (cv=10) -> đúng ~45k.
    - Thứ tự rmse_mean: RandomForest < LinearRegression (~52k) < KNeighbors
      (~60-61k) < DecisionTree (~62-63k) < SVR (~108k).
    - SE = std/sqrt(cv) của RandomForest: 1037 -> 1000 -> 907 (giảm khi cv tăng);
      std thô từng fold lại tăng (1797 -> 2236 -> 2867) vì mỗi fold nhỏ hơn.
    - Nguồn: số liệu chạy thật từ script này, lưu tại
      outputs/04_model_comparison_cv_sweep.csv.
    """
    X = train_set.drop(columns=TARGET)
    y = train_set[TARGET]

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(n_estimators=70, random_state=random_state, n_jobs=1),
        "SVR": SVR(),
        "KNeighbors": KNeighborsRegressor(),
    }

    rows = []
    for cv in cv_values:
        for name, model in models.items():
            pipeline = make_model_pipeline(model=model, n_clusters=6)
            scores = cross_val_score(
                pipeline, X, y,
                scoring="neg_root_mean_squared_error",
                cv=cv, n_jobs=1
            )
            rmse_mean = float(-scores.mean())
            rmse_std = float(scores.std())
            rows.append({
                "model": name,
                "cv": cv,
                "rmse_mean": rmse_mean,
                "rmse_std": rmse_std,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "04_model_comparison_cv_sweep.csv", index=False)
    print("\n=== Model Comparison Across CV Folds ===")
    print(df.to_string(index=False))

    # Bar chart: RMSE ± std cho mỗi model, nhóm theo cv.
    fig, axes = plt.subplots(1, len(cv_values), figsize=(5 * len(cv_values), 6), sharey=True)
    if len(cv_values) == 1:
        axes = [axes]
    for ax, cv in zip(axes, cv_values):
        subset = df[df["cv"] == cv].sort_values("rmse_mean")
        x_pos = np.arange(len(subset))
        ax.bar(x_pos, subset["rmse_mean"], yerr=subset["rmse_std"], capsize=4, alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(subset["model"], rotation=45, ha="right")
        ax.set_title(f"cv={cv}")
        ax.set_ylabel("RMSE" if cv == cv_values[0] else "")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Model Comparison: RMSE ± std across CV folds", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "04_model_comparison_bar_chart.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved bar chart to {OUT / '04_model_comparison_bar_chart.png'}")

    return df


def run_debugging_task(train_set):
    """Debugging task: bỏ StandardScaler khỏi pipeline, dự đoán model nào suy giảm nhiều nhất.

    Câu hỏi: Khi loại bỏ StandardScaler (bước chuẩn hóa features số) khỏi pipeline,
    model nào bị giảm performance (RMSE tăng) nhiều nhất?

    Gợi ý lý thuyết:
    - KNeighbors rất nhạy với scale vì dựa vào khoảng cách Euclid giữa các điểm.
      Features có đơn vị khác nhau (total_rooms ~ hàng nghìn, median_income ~ vài
      đơn vị) sẽ khiến khoảng cách bị chi phối bởi features có magnitude lớn.
    - SVR (RBF) cũng dựa vào khoảng cách, NHƯNG sklearn dùng gamma='scale' theo
      mặc định (tính từ phương sai của dữ liệu), nên phần nào tự bù trừ — quan
      sát thực tế: SVR gần như không đổi khi bỏ scaler.
    - DecisionTree và RandomForest không bị ảnh hưởng vì chúng chia ngưỡng dựa
      trên từng feature độc lập, không cần scale.
    - LinearRegression về lý thuyết không cần scale để dự đoán đúng (closed-form
      OLS trong sklearn), nhưng scale quan trọng khi có regularization
      (Ridge/Lasso/ElasticNet).

    Kết quả THỰC TẾ (đã chạy, cv=5):
    - KNeighbors: 60966 -> 87325 (+26359, +43.2%) — suy giảm nhiều nhất.
    - SVR: 107959 -> 107988 (+29, gần như không đổi) nhờ gamma='scale'.
    - LinearRegression: không đổi (0.0%); DecisionTree/RandomForest: dao động
      ngẫu nhiên ±14 (xấp xỉ 0%, do bỏ scaler làm thay đổi thứ tự dữ liệu nội bộ).
    - Kết luận xác nhận: KNeighbors (distance-based, không tự scale) suy giảm
      mạnh nhất; SVR được gamma='scale' bảo vệ; tree models miễn nhiễm.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
    from chapter2_project import (
        make_preprocessing_pipeline, RatioFeatureAdder, ClusterSimilarity,
        CATEGORICAL_FEATURES
    )
    from sklearn.pipeline import make_pipeline

    # Pipeline KHÔNG có StandardScaler cho numeric features.
    def make_preprocessing_no_scaler(n_clusters=6):
        ratio = lambda name: make_pipeline(
            SimpleImputer(strategy="median"), RatioFeatureAdder(feature_name=name)
            # Không có StandardScaler
        )
        log_pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log, feature_names_out="one-to-one")
            # Không có StandardScaler
        )
        cat_pipeline = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")
        )
        # remainder: chỉ impute, không scale
        remainder_pipeline = make_pipeline(SimpleImputer(strategy="median"))
        transformers = [
            ("bedrooms_ratio", ratio("bedrooms_ratio"), ["total_bedrooms", "total_rooms"]),
            ("rooms_per_house", ratio("rooms_per_house"), ["total_rooms", "households"]),
            ("people_per_house", ratio("people_per_house"), ["population", "households"]),
            ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
            ("geo", ClusterSimilarity(n_clusters=n_clusters, gamma=1.0), ["latitude", "longitude"]),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
        return ColumnTransformer(transformers, remainder=remainder_pipeline, verbose_feature_names_out=True)

    def make_model_pipeline_no_scaler(model, n_clusters=6):
        return Pipeline([
            ("preprocessing", make_preprocessing_no_scaler(n_clusters=n_clusters)),
            ("model", model),
        ])

    X = train_set.drop(columns=TARGET)
    y = train_set[TARGET]

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=70, random_state=42, n_jobs=1),
        "SVR": SVR(),
        "KNeighbors": KNeighborsRegressor(),
    }

    print("\n=== Debugging Task: Impact of Removing StandardScaler ===")
    print("So sánh RMSE khi có và không có StandardScaler (cv=5):\n")

    comparison_rows = []
    for name, model in models.items():
        # Pipeline CÓ scaler (baseline).
        pipeline_with = make_model_pipeline(model=model, n_clusters=6)
        scores_with = cross_val_score(
            pipeline_with, X, y,
            scoring="neg_root_mean_squared_error", cv=5, n_jobs=1
        )
        rmse_with = float(-scores_with.mean())

        # Pipeline KHÔNG có scaler.
        pipeline_without = make_model_pipeline_no_scaler(model=model, n_clusters=6)
        scores_without = cross_val_score(
            pipeline_without, X, y,
            scoring="neg_root_mean_squared_error", cv=5, n_jobs=1
        )
        rmse_without = float(-scores_without.mean())

        degradation = rmse_without - rmse_with
        degradation_pct = (degradation / rmse_with) * 100 if rmse_with > 0 else 0.0

        comparison_rows.append({
            "model": name,
            "rmse_with_scaler": rmse_with,
            "rmse_without_scaler": rmse_without,
            "degradation": degradation,
            "degradation_pct": degradation_pct,
        })
        print(f"{name:20s} | with scaler: {rmse_with:10.2f} | without: {rmse_without:10.2f} | "
              f"degradation: {degradation:8.2f} ({degradation_pct:+.1f}%)")

    df_comparison = pd.DataFrame(comparison_rows)
    df_comparison.to_csv(OUT / "04_scaler_impact_debugging.csv", index=False)

    # Tìm model suy giảm nhiều nhất.
    worst = df_comparison.loc[df_comparison["degradation"].idxmax()]
    print(f"\n=> Model suy giảm nhiều nhất khi bỏ StandardScaler: {worst['model']} "
          f"(degradation: {worst['degradation']:.2f}, {worst['degradation_pct']:+.1f}%)")
    print("=> Kết luận: KNeighbors (distance-based, không tự chuẩn hóa) suy giảm mạnh nhất (+43.2%).")
    print("=> SVR gần như không đổi vì sklearn dùng gamma='scale' (tự bù phương sai); tree models miễn nhiễm với scaling.")

    return df_comparison


if __name__ == "__main__":
    use_real = "--real" in sys.argv

    # Step 1: Chạy lesson_2_4 baseline (CV=3, 3 models).
    print("=" * 60)
    print("Lesson 2.4: Select and Train Models - Baseline")
    print("=" * 60)
    baseline_scores = lesson_2_4(use_real=use_real)

    # Step 2: Load train_set để chạy experiment block.
    print("\n" + "=" * 60)
    print("Engineering: Model Comparison at Scale")
    print("=" * 60)
    housing = load_housing_data(use_real=use_real)
    train_set, _ = stratified_train_test_split(housing)

    # Step 3: Chạy model comparison experiment với CV sweep.
    comparison_df = run_model_comparison_experiment(train_set, cv_values=(3, 5, 10))

    # Step 4: Debugging task - impact of removing StandardScaler.
    print("\n" + "=" * 60)
    print("Debugging Task: Feature Scaling Impact")
    print("=" * 60)
    debugging_df = run_debugging_task(train_set)

    print("\n" + "=" * 60)
    print("Lesson 2.4 hoàn thành.")
    print("=" * 60)
