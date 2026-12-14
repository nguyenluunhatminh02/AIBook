# Lesson 9.1 — Interactive HTML

Trang tương tác cho bài 9.1 của Chapter 9 (Unsupervised Learning).

## Files

- `interactive_lesson_9_1.html` — trang HTML tương tác (5 khối Theory → Implementation → Experiment → Engineering → Assessment)
- `lesson_9_1_unsupervised_fundamentals.ipynb` — notebook Jupyter chạy lại toàn bộ 5 thí nghiệm (K-Means không nhãn, Lloyd, khởi tạo, chọn k, shape)
- `generate_solutions.py` — script sinh dữ liệu bằng scikit-learn
- `lesson_9_1_solutions.json` — dữ liệu đã tiền tính, được nhúng vào HTML
- `outputs/` — các ảnh PNG và CSV minh họa
- `requirements.txt` — dependencies

## Cách chạy

```bash
pip install -r requirements.txt
python generate_solutions.py
# Mở interactive_lesson_9_1.html trong trình duyệt
```

## Thiết kế

Theo template 5 khối chuẩn (chapter6_1). JSON nhúng inline, không chạy `.fit()` trong browser.
LocalStorage keys: `l91-progress` (checklist), `l91-theme` (dark/light).
