"""Lesson 2.3 lab — Data preparation pipelines.

PROBLEM FIRST: housing có 30 ô thiếu total_bedrooms và cột phân loại ocean_proximity.
Cách cũ: impute/encode tay từng cột TRƯỚC khi split → median tính từ toàn bộ 2000 dòng
rò vào test (data leakage), RMSE bị đánh giá thấp giả tạo. Pipeline gộp các bước
vào 1 object, fit 1 lần trên train, transform cả train lẫn test → không leakage.

EXPECTED OUTPUT (seed 42, synthetic): Prepared matrix shape: (1600, 22); Any non-finite values: False

CẤU TRÚC ColumnTransformer (make_preprocessing_pipeline trong chapter2_project.py)
— mỗi transformer nhận (tên nhánh, pipeline, danh sách cột input):

    ColumnTransformer([
        # nhánh 1-3: tính 3 tỷ lệ then chốt, mỗi nhánh impute median → RatioFeatureAdder → StandardScaler
        ("bedrooms_ratio",  [median_imputer, RatioFeatureAdder, scaler], ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", [median_imputer, RatioFeatureAdder, scaler], ["total_rooms", "households"]),
        ("people_per_house",[median_imputer, RatioFeatureAdder, scaler], ["population", "households"]),
        # nhánh log: 5 cột lệch phải → impute median → np.log → scaler (tránh NaN lan vào log)
        ("log", [median_imputer, FunctionTransformer(np.log), scaler],
                ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
        # nhánh geo: KMeans 8 cụm trên lat/long rồi RBF similarity → 8 features
        ("geo", ClusterSimilarity(n_clusters=8, gamma=1.0), ["latitude", "longitude"]),
        # nhánh cat: ocean_proximity → impute mode → one-hot (handle_unknown="ignore")
        ("cat", [mode_imputer, OneHotEncoder(handle_unknown="ignore")], ["ocean_proximity"]),
    ], remainder=median_imputer + scaler)   # cột sót (housing_median_age) đi nhánh dự phòng
    # verbose_feature_names_out=True → tên cột có tiền tố nhánh (log__, geo__, cat__…) → 22 features audit được

PARAMETER EXPERIMENTS (chạy và ghi lại):
  E1. Bỏ SimpleImputer → NaN còn tồn tại khi có missing → assert fail.
  E2. Bỏ StandardScaler → RMSE CV của SVR/LinearRegression tăng rõ so với có scaler.
  E3. LEAKAGE BUG: fit scaler trên FULL 2000 dòng rồi split → scaler.mean_ lệch so với
      fit trên 1600 train; so sánh trực tiếp 2 giá trị mean.
      (E3 được chạy ngay trong khối __main__ bên dưới — so sánh scaler.mean_.)

DEBUG TASKS:
  D1. "What happens if you fit the scaler on the full dataset before splitting?"
      → so sánh StandardScaler.mean_, giải thích vì sao test RMSE bias thấp.
  D2. Bỏ nhánh geo (KMeans) trong ColumnTransformer → shape (1600, 14) thay vì (1600, 22);
      dự đoán model nào kém nhất.

SOCRATIC: (1) Vì sao Pipeline fit 1 lần lại dùng được cho cả train lẫn test?
(2) Ordinal vs one-hot — khi nào mỗi loại hợp lệ, vì sao ocean_proximity dùng one-hot?
(3) handle_unknown='ignore' bảo vệ lỗi gì ở production?
KNOWLEDGE MAP: 2.1 split → (bài này) fit pipeline trên train ONLY → 2.4 cross_val_score
(pipeline tự fit mỗi fold) → 2.5 GridSearchCV.
MASTERY: L1 biết 22 features; L2 giải thích fit-full-data là leakage; L3 tự chạy E1–E3;
L4 thiết kế pipeline cho bài toán mixed types + missing + skew.
ARTIFACTS: outputs/03_prepared_feature_names.csv, 03_prepared_sample_rows.csv,
03_preprocessing_summary.json (do lesson_2_3() ghi lại mỗi lần chạy).
"""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from run_chapter2 import lesson_2_3, lesson_2_1
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__":
    prep, X_prepared = lesson_2_3(use_real="--real" in sys.argv)
    assert X_prepared.shape == (1600, 22), f"Expected (1600, 22), got {X_prepared.shape}"
    assert np.isfinite(X_prepared).all(), "Any non-finite values found in prepared matrix"
    print("Any non-finite values:", not np.isfinite(X_prepared).any())

    # E3 leakage demo: fit scaler full-data vs train-only, so sánh mean_
    housing, train_set, test_set = lesson_2_1(use_real="--real" in sys.argv)
    num_cols = housing.select_dtypes(include="number").columns.drop("median_house_value")
    scaler_full = StandardScaler().fit(housing[num_cols])       # SAI: fit trên toàn bộ 2000 dòng
    scaler_train = StandardScaler().fit(train_set[num_cols])    # ĐÚNG: fit chỉ trên 1600 dòng train
    mean_gap = np.abs(scaler_full.mean_ - scaler_train.mean_)
    print("E3 leakage — scaler.mean_ lệch max:", float(mean_gap.max()))
    print("E3 (full vs train) mean[0]:", float(scaler_full.mean_[0]), "vs", float(scaler_train.mean_[0]))
    assert mean_gap.max() > 0, "Expected scaler.mean_ lệch giữa fit-full và fit-train"
    print("E3: fit scaler trên toàn bộ dữ liệu trước khi split → data leakage (D1).")
