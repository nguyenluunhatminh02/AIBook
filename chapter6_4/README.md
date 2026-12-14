# Lesson 6.4 — Decision Tree Regression

Bài thực hành Chapter 6 theo sách *Hands-On Machine Learning* (Aurélien Géron),
phần **Decision Trees Regression**: cây hồi quy dự đoán giá trị liên tục bằng
trung bình trong lá (cost = MSE), xấp xỉ hàm bằng các **bước ngang** — và khi
nào cây beat Linear Regression.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_6_4.html` | Trang học tương tác 5 khối, lab vẽ đường steps |
| `generate_solutions.py` | 10 cây hồi quy (quadratic + sine × 5 depths) + biểu đồ |
| `lesson_6_4_solutions.json` | 10 cây nhúng cho demo HTML |
| `outputs/lesson_6_4_metrics.csv` | Bảng MSE/MAE/R² hold-out |
| `outputs/01_regression_steps.png` | Đường bậc thang depth 1/3/None trên quadratic |
| `outputs/02_depth_comparison.png` | Train/test MSE theo max_depth |

## Setup & chạy

```bash
cd chapter6_4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_6_4.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Hold-out 75/25, random_state=42.

**Quadratic** (y = x² + noise 0.15, n=100):

| depth | train MSE | test MSE | R² | leaves |
| --- | --- | --- | --- | --- |
| 1 | 0.0697 | 0.1203 | −0.050 | 2 |
| 2 | 0.0288 | 0.0301 | 0.738 | 4 |
| 5 | 0.0081 | 0.0236 | 0.794 | 28 |
| None | 0.0000 | 0.0229 | 0.800 | 75 |

**Sine** (y = sin(2.5x) + noise 0.2, n=120): depth=5 test MSE 0.0578 (R² 0.889);
depth=None train MSE 0 nhưng test MSE 0.0600 — overfit.

- **LinearRegression trên quadratic: test MSE = 0.1575** — cây depth=2
  (0.0301) tốt hơn **hơn 5 lần** vì parabol không phải đường thẳng.
- depth=1 quadratic cho R² âm (−0.050) — tệ hơn cả dự đoán trung bình.

## Bài học chính

1. **Cây hồi quy = trung bình trong lá** → đồ thị là **cước thang ngang**,
   không phải đường cong mượt.
2. **Không phải lúc nào cây cũng thắng linear**: linear tốt nếu dữ liệu
   thực sự tuyến tính; ở đây parabol → cây thắng.
3. **Depth quá cao → train MSE = 0** nhưng test không tốt thêm — overfit
   cũng tồn tại ở hồi quy.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning*, Ch.6 — Decision Trees
Regression. Bước tiếp theo: **Lesson 6.5 — Sensitivity & Limitations**.
