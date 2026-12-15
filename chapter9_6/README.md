# Lesson 9.6 — Color Image Segmentation với K-Means

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Pixel → điểm 3D trong RGB: reshape ảnh `(512, 512, 3)` → `(262144, 3)`.
2. K-Means clustering trên giá trị RGB — gom pixel giống màu thành k cluster.
3. Thay mỗi pixel bằng centroid của cluster → ảnh chỉ còn k màu (color quantization).
4. Inertia vs k — elbow method để chọn k.
5. Color segmentation ≠ Semantic segmentation — K-Means không hiểu vật thể.
6. Practical use: preprocessing, posterize, green-screen removal, lossy compression.

## Files

- `interactive_lesson_9_6.html` — browser lab: đổi k, xem ảnh segmented, inertia, bảng metrics.
- `lesson_9_6_image_segmentation.py` — script gốc: fit K-Means k=3/8/16, lưu ảnh & plot.
- `lesson_9_6_image_segmentation.ipynb` — notebook tái tạo cùng experiment (6 cells).
- `generate_solutions.py` — script sinh dữ liệu cho HTML lab.
- `lesson_9_6_solutions.json` — payload ~1MB cho HTML lab (ảnh downsample 128×128 + metrics).
- `outputs/01_original_image.png` — ảnh astronaut gốc.
- `outputs/02_segmentation_comparison.png` — so sánh original vs segmented k=3/8/16.
- `outputs/03_inertia_vs_k.png` — đồ thị elbow.
- `outputs/lesson_9_6_metrics.csv` — 3 dòng metrics.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lesson_9_6_image_segmentation.py
python generate_solutions.py
```

Mở `interactive_lesson_9_6.html` trong browser. Trang chỉ render kết quả từ JSON — không `.fit()` trong JavaScript.

## Verified results

Chạy `python lesson_9_6_image_segmentation.py` (seed 42, astronaut 512×512 = 262,144 pixel RGB):

**Input**: shape (512, 512, 3), 262,144 pixels, feature vector RGB = 3 features.

**K-Means color segmentation** (k-means++, n_init=3, max_iter=100, random_state=42):

| k | Inertia | Iterations | Unique colors |
|---|---------|------------|---------------|
| 3 | 732,567,296 | 5 | 3 |
| 8 | 206,649,728 | 22 | 8 |
| 16 | 88,105,008 | 72 | 16 |

**Key observations:**
- Inertia giảm ~3.5× khi tăng k từ 3 → 8, và ~2.3× khi tăng k từ 8 → 16.
- Elbow thường ở k=8: chi tiết tốt (khuôn mặt, mũ, áo, nền) mà không quá nhiều màu.
- Iterations tăng theo k (5 → 22 → 72) — K-Means cần nhiều vòng lặp hơn để hội tụ với nhiều cluster.
- Color reduction: k=8 giảm ~14.2K lần số màu (113.382 màu riêng biệt của ảnh xuống 8).

## Important interpretation notes

- **Color segmentation chỉ nhìn RGB**: hai pixel cùng màu xanh — một ở cái mũ, một ở nền trời — sẽ về cùng cluster.
- **Không phải semantic segmentation**: phân biệt "đây là người, đây là nền" cần deep learning (U-Net, Mask R-CNN).
- **Nhạy cảm với ánh sáng**: cùng vật thể nhưng chỗ có bóng → màu khác → cluster khác.
- **Cải tiến**: thêm tọa độ (x, y) vào feature vector → cluster theo cả màu lẫn vị trí (superpixel); dùng LAB color space thay RGB.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "Image Segmentation".
