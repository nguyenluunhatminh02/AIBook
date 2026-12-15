# Lesson 9.9 — DBSCAN on Two Moons

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. DBSCAN concepts — core / border / noise points, `eps` và `min_samples`.
2. `eps` quyết định kết quả: 0.05 (7 cụm, 77 noise) vs 0.20 (2 cụm, ARI=1.0).
3. K-Means vs DBSCAN trên hai nửa trăng — ARI 0.2393 vs 1.0000.
4. DBSCAN không có `predict()` — KNN workaround trên core samples + từ chối nếu xa hơn `eps`.
5. Biểu đồ 4 panel: ground truth, K-Means, hai mức `eps`.
6. Đối chiếu số liệu giữa notebook, script và JSON đã sinh.

## Files

- `interactive_lesson_9_9.html` — browser lab: đổi `eps`, chuyển view, bảng số liệu thật.
- `generate_solutions.py` — script sinh dữ liệu (2 DBSCAN + K-Means + KNN workaround + biểu đồ).
- `lesson_9_9_solutions.json` — payload cho HTML lab (dataset, labels, số liệu).
- `lesson_9_9_dbscan.ipynb` — notebook tái lập toàn bộ experiment.
- `outputs/dbscan_comparison.png` — biểu đồ 4 panel từ script thật.
- `README.md` — tài liệu này.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scikit-learn matplotlib jupyter
python generate_solutions.py
jupyter notebook lesson_9_9_dbscan.ipynb
```

Open `interactive_lesson_9_9.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, `make_moons` 1000 samples, noise=0.05):

**Dataset**: X shape: (1000, 2)

**DBSCAN eps=0.05, min_samples=5**: clusters=7, noise=77, core=808, border=115, ARI=0.3064

**DBSCAN eps=0.20, min_samples=5**: clusters=2, noise=0, core=1000, border=0, ARI=1.0000

**K-Means k=2**: inertia=403.6797, ARI=0.2393

**KNN workaround** (`n_neighbors=50` trên core points, threshold=0.2):

- X_new = [[-0.5, 0.0], [0.0, 0.5], [1.0, -0.1], [2.0, 1.0]]
- KNN predicted = [1, 0, 1, 0]; nearest-core distances = [0.430, 0.022, 0.060, 0.484]
- Sau từ chối: **[-1, 0, 1, -1]**

**Key observations:**

- `eps` là tham số nhạy nhất: 0.05 → 7 cụm + 77 noise (cụm vỡ thành mảnh), 0.20 → 2 cụm + 0 noise (ARI hoàn hảo).
- K-Means có inertia=403.68 nhưng ARI chỉ 0.2393 — cụm hình cầu cắt dọc, gãy hình cong hai nửa trăng.
- DBSCAN không có `predict()` — KNN workaround trên `dbscan.components_` + từ chối nếu khoảng cách > `eps`.

## Important interpretation notes

- **Core / border / noise**: core có ≥ `min_samples` điểm trong `eps`; border nằm trong `eps` của một core nhưng không đủ để là core; còn lại là noise (nhãn −1).
- **Ground truth chỉ để đánh giá**: DBSCAN và K-Means chỉ nhận `X`; `y_true` dùng tính ARI post-fit, không truyền vào mô hình.
- **Không có free lunch**: chọn `eps` bằng k-distance graph; `min_samples` mặc định 5.
- **Production**: chuẩn hóa (scaler) trước DBSCAN vì `eps` là khoảng cách tuyệt đối; cân nhắc HDBSCAN nếu dữ liệu nhiều chiều.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "DBSCAN".
