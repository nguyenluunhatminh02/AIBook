# Lesson 9.10 — Other Clustering Algorithms

Trang tương tác + notebook cho bài 9.10 của Chapter 9 (Unsupervised Learning): so sánh 5 thuật toán phân cụm còn lại trên cùng dataset hai mặt trăng.

## Topics

1. Agglomerative Clustering (single linkage) — hợp nhất từ dưới lên.
2. BIRCH — cây CF-tree tổng hợp từng cụm con.
3. Mean Shift — trượt theo gradient mật độ (bandwidth ước lượng).
4. Affinity Propagation — chọn exemplar bằng message passing.
5. Spectral Clustering — đồ thị k-NN, eigenvector, rồi K-Means.
6. Đánh giá bằng **ARI (Adjusted Rand Index)** — đúng số cụm ≠ đúng phân hoạch.

## Files

- `interactive_lesson_9_10.html` — lab tương tác: đổi thuật toán, bảng ARI (5 khối Theory → Implementation → Experiment → Engineering → Assessment).
- `lesson_9_10_other_clustering_algorithms.ipynb — notebook reproduce experiment (10 cells): fit 5 thuật toán, đối chiếu JSON/CSV, biểu đồ ARI.
- `generate_solutions.py` — script fit 5 thuật toán, tính ARI, xuất JSON/CSV/biểu đồ.
- `lesson_9_10_solutions.json` — payload 500 điểm + 6 view (ground truth + 5 thuật toán) nhúng vào HTML.
- `outputs/lesson_9_10_metrics.csv` — bảng clusters / noise / ARI (5 dòng).
- `outputs/01_two_moons_ground_truth.png` — ground truth 2 mặt trăng (evaluation only).
- `outputs/02_clustering_comparison.png` — 6 panel: ground truth + 5 thuật toán.
- `outputs/03_ari_comparison.png` — bar chart ARI của 5 thuật toán.
- `requirements.txt` — numpy, scikit-learn, matplotlib.

## Run on Linux

```bash
cd chapter9_10
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py   # 5 thuật toán trên two moons → JSON + CSV + 3 PNG
jupyter notebook lesson_9_10_other_clustering_algorithms.ipynb
```

Open `interactive_lesson_9_10.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, `make_moons(n_samples=500, noise=0.06)` — 250/250 mẫu):

**Dataset**: X shape (500, 2), true clusters = 2, MeanShift bandwidth = **0.6838**

**Algorithm comparison** (ARI vs ground truth):

| Algorithm | Clusters | Noise | ARI |
|---|---|---|---|
| Agglomerative (single linkage) | 2 | 0 | **1.0000** |
| Spectral Clustering | 2 | 0 | **1.0000** |
| BIRCH (threshold=0.15, branching_factor=50) | 2 | 0 | 0.5829 |
| Mean Shift (bandwidth=0.6838, bin_seeding) | 3 | 0 | 0.3705 |
| Affinity Propagation (damping=0.75) | 13 | 0 | 0.1545 |

**Key observations:**

- Hai ARI 1.0000: Agglomerative (single) và Spectral phân hoạch trùng ground truth — cả hai bám cấu trúc chuỗi/đồ thị của hai moons.
- BIRCH đúng số cụm (2) nhưng sai ranh giới → ARI 0.5829; nhìn `n_clusters` một mình sẽ kết luận sai.
- Mean Shift over-segment: bandwidth 0.6838 tìm 3 mode thay vì 2 → ARI 0.3705.
- Affinity Propagation tự chọn 13 exemplars → ARI 0.1545 (tệ nhất bảng); O(n²) bộ nhớ tin nhắn.
- Điểm nhiễu = 0 với mọi thuật toán trên dataset này (không thuật toán nào gán nhãn -1).

## Important interpretation notes

- **Đúng số cụm ≠ đúng phân hoạch**: BIRCH trả đúng 2 cụm mà ARI chỉ 0.5829 — luôn cần metric số (ARI) thay vì nhìn scatter phán "có vẻ ổn".
- **Ground truth chỉ để chấm**: `y_true` không bao giờ truyền vào `fit()` — chỉ dùng cho `adjusted_rand_score` sau khi fit.
- **Tham số nhạy**: bandwidth (Mean Shift), threshold (BIRCH), preference/damping (Affinity Propagation) quyết định số cụm — phải tune theo dữ liệu.
- **Chọn thuật toán theo hình dạng**: chuỗi/đồ thị → Agglomerative single / Spectral; không biết số cụm → Mean Shift; dữ liệu lớn/streaming → BIRCH; cụm phi tuyến → Spectral.
- **Cảnh báo sklearn là thật**: Spectral có thể báo "Graph is not fully connected" — kiểm tra warning thay vì bỏ qua.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, sections "Other Clustering Algorithms" (Agglomerative, BIRCH, Mean Shift, Affinity Propagation, Spectral Clustering).
