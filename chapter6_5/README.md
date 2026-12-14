# Lesson 6.5 — Sensitivity & Limitations

Bài thực hành Chapter 6 theo sách *Hands-On Machine Learning* (Aurélien Géron),
phần giới hạn của cây quyết định: ranh giới **axis-aligned** nhạy với xoay
dữ liệu, và cây **bất ổn định** với mẫu training mới (bootstrap) — lý do cần
ensemble ở các bài sau.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_6_5.html` | Trang học tương tác 5 khối, lab xoay góc + bootstrap |
| `generate_solutions.py` | Grid xoay 0–90° + 10 run bootstrap + biểu đồ |
| `lesson_6_5_solutions.json` | Dữ liệu nhúng cho demo HTML |
| `outputs/lesson_6_5_metrics.csv` | Bảng rotation + bootstrap |
| `outputs/01_rotation_sensitivity.png` | Accuracy cây vs Logistic theo góc xoay |
| `outputs/02_instability_bootstrap.png` | First split + số lá qua 10 bootstrap run |

## Setup & chạy

```bash
cd chapter6_5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_6_5.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: Iris 2 features (petal length/width), 150 mẫu.

**Rotation 0–90° (step 10°), cây full-depth:**

- Train accuracy **giữ 99.3% ở mọi góc** — nhưng **cấu trúc cây đổi**:
  depth dao động 5–7, số lá 6–9, rules khác nhau → diễn giải không ổn định.
- **Logistic Regression: 96.7% tại mọi góc** (rotation-invariant).
- Đây là điểm mấu chốt *trên dataset này*: accuracy không rơi, nhưng
  *cây học được* thay đổi theo góc — không nên kết luận "xoay = accuracy
  giảm" khi số liệu thật không nói vậy.

**Bootstrap 10 run (80% mẫu không hoàn lại):**

- Accuracy trên toàn bộ dữ liệu: mean **98.6%**, std **0.7%**, min 97.3%,
  max 99.3%.
- **4 first-split khác nhau** trong 10 run: petal length ≤ 2.35/2.45 và
  petal width ≤ 0.75/0.8 — thêm/bớt vài mẫu là cây đổi hoàn toàn rule đầu.
- Depth 4–6, số lá dao động theo run.

## Bài học chính

1. **Axis-aligned splits**: cây chỉ cắt song song trục — xoay dữ liệu là
   cây phải học lại từ đầu với cấu trúc khác.
2. **Bất ổn định**: một sample đổi → split khác → cả cây khác. Accuracy
   có thể vẫn cao nhưng *diễn giải* thì không ổn.
3. **Đây là động lực cho ensemble**: Random Forest (bài 7) gộp nhiều cây
   bootstrap khác nhau để ổn định dự đoán.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning*, Ch.6 — Sensitivity
to Training Data / instabilité. Bước tiếp theo: **Lesson 6.6 — Trees in
Practice**.
