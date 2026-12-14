# Lesson 9.2 — Interactive HTML

Trang tương tác cho bài 9.2 của Chapter 9 (Unsupervised Learning).

## Files

- `interactive_lesson_9_2.html` — trang HTML tương tác (5 khối Theory → Implementation → Experiment → Engineering → Assessment)
- `generate_solutions.py` — script sinh dữ liệu bằng scikit-learn
- `lesson_9_2_solutions.json` — dữ liệu đã tiền tính, được nhúng vào HTML
- `outputs/` — các ảnh PNG và CSV minh họa
- `requirements.txt` — dependencies

## Cách chạy

```bash
pip install -r requirements.txt
python generate_solutions.py
# Mở interactive_lesson_9_2.html trong trình duyệt
```

## Thiết kế

Theo template 5 khối chuẩn (chapter6_1). JSON nhúng inline, không chạy `.fit()` trong browser.
LocalStorage keys: `l92-progress` (checklist), `l92-theme` (dark/light).
