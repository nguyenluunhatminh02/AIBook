# %% [markdown]
# # Lesson 4.6 — Logistic Regression
#
# **English:** Logistic Regression estimates the probability of a positive class using the sigmoid function.
# **Tiếng Việt:** Logistic Regression ước lượng xác suất thuộc lớp dương bằng hàm sigmoid, sau đó dùng ngưỡng để dự đoán nhãn.
#
# We use Iris petal width to predict whether a flower is Iris virginica, following the binary-classification example in the chapter.
#
# %% [markdown]
# ## 0. Problem First
#
# **Vì sao không dùng Linear Regression cho phân loại?**
# - Output của bài phân loại là nhãn {0,1} (hoặc xác suất), nhưng Linear Regression dự báo giá trị thực có thể <0 hoặc >1 — vô nghĩa về xác suất.
# - MSE phạt sai số bình phương theo thang đo hồi quy; với label 0/1 và prediction kẹt gần 0/1, gradient gần như bằng 0 → học chậm / không hội tụ về ranh giới đúng.
# - Logistic Regression thay MSE bằng **log-loss** và nén score qua **sigmoid** → luôn trả về xác suất trong (0,1).
#
# **Câu hỏi Socratic (5):**
# 1. Nếu y ∈ {0,1} mà mô hình trả về 2.7, bạn diễn giải thế nào?
# 2. Hàm nào biến mọi số thực thành xác suất mà vẫn giữ thứ tự (score lớn → xác suất lớn)?
# 3. "Xác suất = 0.5" tương ứng ranh giới quyết định ở đâu trên trục score?
# 4. Vì sao phạt log-loss nặng hơn MSE khi prediction sai "tự tin" (p≈0 trong khi y=1)?
# 5. Bài 4.2 (MSE) và bài này dùng chung kỹ thuật tối ưu nào — khác nhau ở đâu?
#
# **Liên kết 4.2:** MSE không hợp classification → chuyển sang log-loss; cùng khung gradient descent, chỉ khác hàm mất mát và bước kích hoạt (sigmoid).
#
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, log_loss

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_6"
OUT.mkdir(parents=True, exist_ok=True)
iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]].to_numpy()
y = (iris.target_names[iris.target.to_numpy()] == "virginica").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)

# %% [markdown]
# ## Expected output (từ outputs/lesson_4_6/summary.json — đã chạy, khớp ±0.001)
# - test_accuracy = 0.9737, test_log_loss = 0.2462
# - intercept = −6.3535, coefficient = 3.8151
# - decision_boundary_pet_width = 1.6654 cm
# - confusion_matrix = [[25, 0], [1, 12]] (25 not-virginica đúng, 12 virginica đúng, 1 virginica nhầm thành not-virginica)
# Lệch >0.01 → kiểm tra random_state=42, stratify=y, version sklearn.
#
# **Nguồn số:** file `chapter4_complete/outputs/lesson_4_6/summary.json` (output đã chạy trước đó của lesson này).

# %% [markdown]
# ## 1. Sigmoid function
#
# The logistic function maps any real-valued score to a probability between 0 and 1.
# %%
def sigmoid(t):
    t = np.clip(t, -500, 500)
    return 1 / (1 + np.exp(-t))

scores = np.linspace(-8, 8, 400)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(scores, sigmoid(scores), lw=2)
ax.axhline(.5, color="gray", ls="--"); ax.axvline(0, color="gray", ls=":")
ax.set(xlabel="Logit / score", ylabel="Probability", title="The logistic (sigmoid) function", ylim=(-.03, 1.03))
ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT / "01_sigmoid_function.png", dpi=160); plt.close(fig)

# %% [markdown]
# ## Visual Intuition — đọc Hình 01 (và Hình 02 phía dưới)
#
# **Hình 01 (sigmoid):** trục ngang = logit/score, trục dọc = xác suất.
# - **Asymptote tại 0 và 1** = cận dưới/trên xác suất — sigmoid không bao giờ trả về ngoài [0,1].
# - **Midpoint tại logit = 0** → p = 0.5 = ngưỡng bỏ phiếu mặc định (đường gạch ngang/xám).
# - **Độ dốc tại midpoint = |coefficient|/4** — coefficient lớn → chuyển tiếp sắc nét hơn → mô hình "tự tin" hơn khi xa ranh giới.
#
# **Link code:** `sigmoid(t) = 1/(1+exp(-t))` nén mọi score thực về [0,1]; với score=0 → 0.5, score=+2 → ≈0.88, score=−2 → ≈0.12.
#
# **Hình 02 (probabilities — xem cuối file):** chấm train theo petal width, đường xanh = P(virginica), đường đen đứt = ranh giới ≈ 1.67 cm. Càng xa ranh giới, xác suất bão hòa về 0/1. **Logistic regression vẽ MỘT đường ranh giới (điểm trên trục petal width) — ranh giới luôn tuyến tính trong không gian đặc trưng.**

# %% [markdown]
# ## 2. Fit a binary Logistic Regression classifier
#
# `C` is the inverse regularization strength in scikit-learn: smaller C means stronger regularization.
# %%
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= .5).astype(int)
metrics = {
    "test_accuracy": float(accuracy_score(y_test, pred)),
    "test_log_loss": float(log_loss(y_test, proba)),
    "intercept": float(model.intercept_[0]),
    "coefficient": float(model.coef_[0,0]),
    "decision_boundary_pet_width": float(-model.intercept_[0] / model.coef_[0,0]),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
}
(OUT / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
pd.DataFrame([metrics | {"confusion_matrix": json.dumps(metrics["confusion_matrix"])}]).to_csv(OUT / "logistic_metrics.csv", index=False)

# %% [markdown]
# ## Math Intuition & Minimal Derivation
#
# **Level 1 — Intuition:** Xác suất phải trong [0,1] và tăng theo "điểm tín nhiệm" (logit). Hàm nào biến ℝ → (0,1) và đạo hàm đẹp? → sigmoid σ(t) = 1/(1+e⁻ᵗ). Nếu C tăng thì regularization yếu hơn.
#
# **Level 2 — Meaning:**
# - z = θ₀ + θ₁·(petal width) là **logit**; σ(z) = P(y=1|x).
# - θ₁ = 3.815 (summary.json) nghĩa là mỗi 1 cm petal width nhân **log-odds** lên e^3.815 ≈ 45 lần.
# - Ranh giới: z = 0 → petal width = −θ₀/θ₁ = 1.6654 cm (dòng code `-model.intercept_[0]/model.coef_[0,0]`).
# - Tại sao **không dùng MSE** cho classification? MSE phạt sai số bình phương → với label 0/1 và prediction gần 0 hoặc 1, gradient rất nhỏ → học chậm; **log-loss** = −log(p) khi y=1, phạt nặng khi p gần 0 (dự đoán "tự tin nhưng sai").
#
# **Level 3 — Derivation (3 bước, ESSENTIAL):**
# 1. Giả định Bernoulli: P(y=1|x) = σ(θᵀx) → log-odds ln(p/(1−p)) = θᵀx **tuyến tính** → ranh giới p=0.5 tương ứng θᵀx=0 cũng tuyến tính.
# 2. Negative log-likelihood (binary cross-entropy):
#    J(θ) = −(1/m) Σ [yᵢ ln pᵢ + (1−yᵢ) ln(1−pᵢ)] — chính là `log_loss` trong §2.
# 3. Gradient (chain rule, σ' = σ(1−σ)):
#    dJ/dθ = −(1/m) Σ [y·(1−σ)·x − (1−y)·σ·x] → rút gọn → **∇J = (1/m) Xᵀ(σ(Xθ) − y)**.
#    CÙNG CẤU TRÚC gradient MSE bài 4.2, chỉ khác hàm kích hoạt → liên hệ code trực tiếp (`proba = model.predict_proba(...)`).
#
# **TRADE-OFF:** C (sklearn) = nghịch đảo regularization; C nhỏ → θ bị bóp → ranh giới "dễ", dễ underfit.
# **FAILURE:** outlier kéo θ lệch mạnh (log-loss không chặn); feature không tách tuyến tính → accuracy trần.
# **Link sklearn:** `LogisticRegression` dùng gradient này nội bộ qua solver **L-BFGS** (mặc định).

# %% [markdown]
# ## 3. Plot estimated probabilities and the decision threshold
# %%
X_new = np.linspace(0, 2.8, 500).reshape(-1, 1)
p_new = model.predict_proba(X_new)
boundary = metrics["decision_boundary_pet_width"]
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(X_train[:,0], y_train + np.random.RandomState(42).normal(0, .015, len(y_train)), c=y_train, cmap="coolwarm", s=22, alpha=.6, label="Training samples (jittered y)")
ax.plot(X_new[:,0], p_new[:,1], color="tab:green", lw=2.4, label="P(Iris virginica)")
ax.axhline(.5, color="gray", ls="--", label="0.5 threshold")
ax.axvline(boundary, color="black", ls=":", label=f"Decision boundary ≈ {boundary:.2f} cm")
ax.set(xlabel="Petal width (cm)", ylabel="Estimated probability / illustrative class", title="Binary Logistic Regression on Iris", ylim=(-.08, 1.08))
ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "02_logistic_probabilities.png", dpi=160); plt.close(fig)

# %% [markdown]
# ## 4. Parameter experiments — Hãy tự đổi C và ngưỡng
#
# `C` và ngưỡng (threshold) là 2 nốt vặn thực sự của mô hình này. Chạy ô dưới rồi sửa list C/threshold:
# - **C** = nghịch đảo regularization; C nhỏ → θ bị bóp → boundary dịch; C lớn → gần tối ưu không regularization.
# - **Ngưỡng** tăng → FN tăng / FP giảm; ngưỡng 0.5 mặc định rarely optimal.
#
# **Kỳ vọng (chạy trước, khớp summary.json tại C=1/thr=0.5):**
# - C=1, thr=0.5 → accuracy 0.9737, boundary 1.6654 cm, confusion [[25,0],[1,12]]
# - thr=0.3 → boundary dịch trái (nhiều predicted virginica hơn), precision giảm (FP tăng)
# - thr=0.7 → FN tăng, precision tăng
# - C=0.01 → regularization mạnh → boundary ≈ 3.70 cm, accuracy giảm rõ (≈0.66, khoảng 0.65–0.66)
# - C=100 → boundary ≈ 1.65 cm (gần C=1), accuracy gần như không đổi với 1 feature
#
# Kết quả sweep thật (đã chạy offline): xem bảng `C_threshold_sweep.csv` được ghi bởi ô code dưới.

# %%
from itertools import product
rows = []
for C, thr in product([0.01, 0.1, 1.0, 100.0], [0.3, 0.5, 0.7]):
    m = LogisticRegression(C=C, random_state=42).fit(X_train, y_train)
    p = m.predict_proba(X_test)[:, 1]
    pred_t = (p >= thr).astype(int)
    rows.append({
        "C": C,
        "threshold": thr,
        "accuracy": float(accuracy_score(y_test, pred_t)),
        "decision_boundary": float(-m.intercept_[0] / m.coef_[0, 0]),
        "confusion_matrix": confusion_matrix(y_test, pred_t).tolist(),
    })
sweep = pd.DataFrame(rows)
sweep.to_csv(OUT / "C_threshold_sweep.csv", index=False)
print(sweep.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
# Kỳ vọng (điểm chuẩn): C=1, thr=0.5 → accuracy 0.9737, boundary 1.6654

# %% [markdown]
# ## 5. Results interpretation
#
# - **C=1/thr=0.5:** accuracy 0.9737 nhưng FN=1 — mẫu virginica có petal width < 1.67 bị loại. Lỗi do dữ liệu hay do ranh giới tuyến tính 1 chiều? Với chỉ 1 feature, ranh giới là 1 điểm trên trục petal width — không đủ chiều để tách hoàn toàn.
# - **C=0.01 vs C=100:** boundary đổi từ ≈3.70 cm xuống ≈1.65 cm; accuracy đổi từ ≈0.66 lên ≈0.97. Với 112 mẫu train và 1 feature, regularization mạnh (C=0.01) bóp θ quá mức → underfit; C=100 gần như không cần regularization (1 feature → khó overfit).
# - **thr=0.3 vs 0.7:** accuracy có thể giữ nguyên vì ít mẫu nằm giữa 0.3–0.7 — trade-off FP/FN chỉ lộ rõ khi precision/recall đổi lệch nhau (xem confusion_matrix trong bảng sweep).
# - **Caption Hình 02:** scatter train theo petal width, curve xanh = P(virginica), đường đen đứt = boundary ≈ 1.67 cm; chấm càng xa boundary càng bão hòa về 0/1.

# %% [markdown]
# ## 6. Debugging tasks
#
# (1) **Tràn số exp:** trong `sigmoid`, tạm bỏ dòng `t = np.clip(t, -500, 500)` rồi chạy `sigmoid(np.array([-1000, 1000]))` — quan sát `RuntimeWarning: overflow encountered in exp`.
# - **Giải thích:** exp(1000) vượt float64 → inf → 1/(1+inf) = 0 (vẫn đúng); exp(-1000) = 0 → 1/(1+0) = 1 (vẫn đúng); nhưng với giá trị lớn hơn nữa hoặc trong gradient computation, overflow có thể gây **NaN**.
# - `np.clip` là cheap guard cần thiết trong production — clip logit về [−500, 500] không thay đổi sigmoid ở vùng bão hòa nhưng tránh tràn số.
# - Thử cả `np.errstate(over='ignore')` để thấy cảnh báo từ đâu.
#
# (2) **Quên stratify:** bỏ `stratify=y`, chạy lại với random_state khác — với chỉ ~33% mẫu dương (50/150; test 13/38 ≈ 34%), split không stratify có thể thiếu virginica trong train → accuracy rơi bất thường. Lỗi production kinh điển với bài toán lệch lớp.

# %%
print(json.dumps(metrics, indent=2))
print("Classification report:\n", classification_report(y_test, pred, target_names=["Not virginica", "Virginica"]))
print(f"Outputs: {OUT}")

# %% [markdown]
# ## 7. Engineering Application
#
# **(a) Nơi logistic regression dùng trong production:**
# - Baseline classifier cho nhị phân (spam, churn, fraud) — nhanh, interpretable, calibration tốt.
# - Calibration layer / stacking: khi cần xác suất đáng tin cậy làm input cho mô hình khác.
# - CTR prediction (click-through rate) — mô hình tuyến tính trên log-odds vẫn là strong baseline.
# - Medical screening — xác suất + ngưỡng theo cost FP/FN (y tế → hạ ngưỡng về 0.3).
#
# **(b) Key hyperparameters:**
# - `C` = inverse regularization (mặc định 1.0); C nhỏ → regularization mạnh → θ bị bóp.
# - `solver`: `'lbfgs'` (mặc định, L2), `'saga'` cho L1 / ElasticNet; `'liblinear'` cho dữ liệu nhỏ.
# - `class_weight='balanced'` cho dữ liệu lệch lớp (fraud 0.1%) — tự động cân trọng số theo tần suất lớp.
# - `max_iter` — tăng nếu không hội tụ (warning convergence).
#
# **(c) Threshold tuning:**
# - Ngưỡng 0.5 mặc định rarely optimal — sweep threshold vs precision/recall.
# - Chọn theo cost of false positive vs false negative: y tế (FN đắt) → hạ ngưỡng; spam filter (FP đắt) → nâng ngưỡng.
# - Xem confusion matrix trong `C_threshold_sweep.csv` để chọn điểm Pareto.
#
# **(d) Calibration:**
# - Khi predicted probabilities phải reliable (risk scoring, stacking) → `CalibratedClassifierCV`.
# - Logistic regression đã khá well-calibrated mặc định; vẫn nên kiểm tra với reliability curve nếu cần.
#
# **Pipeline sklearn liên quan:** `StandardScaler` (nếu feature khác thang) → `LogisticRegression` → `CalibratedClassifierCV` (tùy chọn) → threshold tuning theo business cost.
# **Outputs đã ghi:** `outputs/lesson_4_6/summary.json`, `logistic_metrics.csv`, `C_threshold_sweep.csv`, 2 hình PNG.

# %% [markdown]
# ## Socratic Questions
# - **Recognition:** sigmoid khác tuyến tính ở đâu? (asymptote tại 0/1, midpoint 0.5, độ dốc |coef|/4)
# - **Understanding:** vì sao log-odds tuyến tính dẫn đến ranh giới tuyến tính? (θᵀx = 0 ↔ p = 0.5)
# - **Application:** accuracy 0.974 — báo cáo metric nào nếu chi phí bỏ sót (FN) cao 10×? (recall/F1 cho lớp dương, không chỉ accuracy)
# - **Analysis:** nâng ngưỡng 0.5 → 0.7, boundary không đổi nhưng FN tăng — vì sao accuracy có thể giữ nguyên? (ít mẫu nằm giữa 0.3–0.7)
# - **Evaluation:** C=100 vs C=0.01 khi chỉ có ~112 mẫu train và 1 feature? Vì sao? (1 feature → khó overfit → regularization gần như không cần)
# - **Creation:** thiết kế pipeline chọn (C, ngưỡng) theo ma trận chi phí cho bài toán chấm nợ (FP = cho vay sai, FN = từ chối khách tốt).

# %% [markdown]
# ## Knowledge Map
# Linear Regression (4.1–4.4) → **Logistic Regression (bài này: thay MSE bằng log-loss + sigmoid)** → Softmax / Multi-class (4.7).
# Gradient Descent (4.2) vẫn là cách tối ưu (sklearn dùng L-BFGS); Regularization (4.4) → `C` ở đây là nghịch đảo regularization.
# Liên hệ: cùng gradient structure (1/m)Xᵀ(pred − y), khác activation (identity vs sigmoid) và loss (MSE vs log-loss).

# %% [markdown]
# ## Mastery Checklist
# - [ ] **L1** Nêu được sigmoid, C, ngưỡng là gì; giải thích vì sao không dùng Linear Regression cho classification.
# - [ ] **L2** Liên hệ được log-loss với gradient (1/m)Xᵀ(σ(Xθ)−y) và dòng code `proba = model.predict_proba(...)`.
# - [ ] **L3** Tự sweep C×ngưỡng, chẩn đoán cảnh báo tràn số exp, giải thích role của `np.clip`.
# - [ ] **L4** Chọn được (C, ngưỡng) theo chi phí FP/FN cho bài toán mới; biết khi nào dùng `CalibratedClassifierCV`.
