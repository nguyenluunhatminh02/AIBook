# Lesson 5.3 — Nonlinear SVM Classification

Bài thực hành Chapter 5, đi theo sách *Hands-On Machine Learning with
Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron), phần **Nonlinear SVM
Classification**. Trọng tâm: vì sao SVM tuyến tính thất bại trên dữ liệu không
tách tuyến tính, và ba cách khắc phục — Polynomial Features, Polynomial Kernel
(kernel trick), Similarity Features + Gaussian RBF.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_5_3.html` | Trang học tương tác 5 khối (Theory → Assessment), đổi kernel/C/gamma |
| `lesson_5_3_nonlinear_svm.ipynb` | Notebook học từng bước (khuyến nghị) |
| `lesson_5_3_nonlinear_svm.py` | Script chạy toàn bộ thí nghiệm một lần |
| `outputs/lesson_5_3_metrics.csv` | Bảng accuracy hold-out (75/25) |
| `lesson_5_3_solutions.json` | 24 mô hình đã train cho demo HTML |
| `outputs/*.png` | 4 biểu đồ từ lần chạy thật |

## Setup

```bash
cd chapter5_3

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Chạy

```bash
# Cách 1 (khuyến nghị): Notebook
jupyter lab lesson_5_3_nonlinear_svm.ipynb

# Cách 2: chạy hết một lần
python lesson_5_3_nonlinear_svm.py

# Cách 3: mở trang tương tác (trình duyệt, không cần server)
#   mở trực tiếp file interactive_lesson_5_3.html
```

Thứ tự học đề xuất: chạy notebook từng cell từ trên xuống, rồi mở
`interactive_lesson_5_3.html` — đổi Kernel, C và Gamma để quan sát decision
boundary. Trang HTML dùng mô hình đã train bằng scikit-learn, lưu tham số vào
JSON; việc tính decision boundary thực hiện trong trình duyệt (không `.fit()`
trong browser).

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(n_samples=300, noise=0.20, random_state=42)`,
split 75% train / 25% test (stratify, seed 42). Sách dùng Two Moons với
100 samples và noise 0.15 — bài này giữ nguyên workflow của sách nhưng
**điều chỉnh dataset** (300 samples, noise 0.20) để thí nghiệm hold-out và
gamma grid có ý nghĩa hơn: đây là *book-aligned experiment với dataset đã
điều chỉnh*, không phải tái tạo nguyên xi kết quả trong sách.

| Model | Train acc | Test acc |
| --- | --- | --- |
| Linear SVM (baseline) | 88.4% | 86.7% |
| Polynomial Features (degree=3) + LinearSVC | 97.3% | 97.3% |
| Polynomial Kernel (degree=3, coef0=1, C=5) | 97.3% | 97.3% |
| Gaussian RBF (γ=1, C=1) | 96.9% | 96.0% |
| RBF cấu hình sách (γ=5, C=0.001) | 50.2% | 49.3% |

Gamma grid với C=1 (test accuracy): γ=0.1 → 84.0%, γ=0.5 → 90.7%,
γ=1 → 96.0%, γ=5 → 96.0%.

Khác biệt đã verify:

- `PolynomialFeatures(degree=3, include_bias=False)`: 2 → 9 features
- Similarity tại x=−1, landmarks [−2, +1], γ=0.3: **0.7408** và **0.3012**
  (≈ 0.74 / 0.30 như trong sách)

## Bài học chính

1. **Cùng 97.3% test accuracy** — cả Polynomial Features lẫn Polynomial Kernel
   đều học được boundary phi tuyến hiệu quả trên split này. Nhưng accuracy
   bằng nhau không có nghĩa hai decision function giống hệt (hai pipeline dùng
   cấu hình tối ưu hóa và feature mapping khác nhau). Kernel Trick chỉ tương
   đương toán học với feature mapping tường minh khi kernel khớp đúng mapping
   tương ứng.
2. **γ và C phải tune cùng nhau**: cấu hình sách γ=5 với C=0.001 chỉ đạt ~50%
   (underfit nặng) — đừng tối ưu một tham số mà quên tham số kia.
3. **Gamma nhỏ → boundary mượt; gamma lớn → boundary uốn quanh từng điểm.**
   Overfit thì giảm γ, underfit thì tăng γ, luôn theo dõi gap train/test.

Các giá trị thuộc dataset và split cụ thể của bài — không phải accuracy đảm
bảo trên dataset khác.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras,
and TensorFlow*, 3rd Edition, O'Reilly — chương về Support Vector Machines,
phần Nonlinear SVM Classification.

Bước tiếp theo: **Lesson 5.4 — SVM Regression**.
