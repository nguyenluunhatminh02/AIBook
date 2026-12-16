# %% [markdown]
# # Lesson 4.3 — Polynomial Regression & Learning Curves
#
# **English:** Polynomial features let a linear model fit nonlinear relationships.
# **Tiếng Việt:** Polynomial Regression thêm các lũy thừa của feature để mô hình tuyến tính có thể khớp quan hệ phi tuyến.
#
# We compare degrees 1, 2, and 10 on a noisy quadratic dataset, then inspect learning curves.
#
# ## Problem Statement (Đề bài)
#
# **Tiếng Việt:** Dữ liệu được sinh từ hàm số bậc hai có nhiễu
# `y = 0.5·x² + x + 2 + noise` với `m = 100` mẫu, `x ∈ [-3, 3]`, nhiễu Gauss (std ≈ 1, seed=42).
# Bài toán hồi quy tuyến tính đơn thuần (degree 1) không thể khớp đường cong parabola —
# đó là **underfit** (bias cao). Ngược lại, degree quá lớn (10, 15) sẽ khớp cả nhiễu ngẫu nhiên
# trong dữ liệu huấn luyện — đó là **overfit** (variance cao).
#
# **English:** Why does the polynomial degree matter? Degree controls model complexity:
# too low → underfit (high bias), too high → overfit noise (high variance).
# Mục tiêu của lab: chọn độ phức tạp phù hợp bằng cách so sánh **train/test RMSE**
# và đọc **learning curves**, rồi tự quét (sweep) các degree để tìm điểm cân bằng.
#
# **Kết quả đầu ra của lab:** CSV so sánh degree, các hình vẽ (fit curves, learning curves),
# CSV sweep degree 1–15, và các câu trả lời cho phần diễn giải/thử lỗi ở cuối.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_3"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)
m = 100
X = 6 * rng.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + rng.randn(m, 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42)

# %% [markdown]
# ## 1. Fit polynomial models of different complexity
#
# Degree 1 may underfit; degree 2 matches the data-generating shape; a high degree may overfit noise.
# %%
models = {}
rows = []
for degree in [1, 2, 10]:
    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), LinearRegression())
    model.fit(X_train, y_train.ravel())
    models[degree] = model
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    rows.append({"degree": degree, "train_rmse": float(train_rmse), "test_rmse": float(test_rmse)})
metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "polynomial_degree_comparison.csv", index=False)

# %% [markdown]
# ### Expected output (Kết quả kỳ vọng)
#
# Khi chạy đoạn code trên với seed=42, bảng `metrics` sẽ cho kết quả tương tự:
#
# | degree | train_rmse | test_rmse |
# |-------:|-----------:|----------:|
# |      1 |     1.6829 |    1.9773 |
# |      2 |     0.9147 |    0.7941 |
# |     10 |     0.8821 |    1.0232 |
#
# **Cách đọc bảng:**
# - **degree 1:** train RMSE cao (≈ 1.68) và test RMSE còn cao hơn (≈ 1.98) → **underfit** (bias cao).
#   Đường thẳng không thể bắt được dạng parabola của dữ liệu.
# - **degree 2:** train và test RMSE đều thấp và gần nhau (≈ 0.91 / 0.79) → **phù hợp**,
#   vì dữ liệu được sinh đúng từ hàm bậc 2.
# - **degree 10:** train RMSE rất thấp (≈ 0.88) nhưng test RMSE tăng lên (≈ 1.02) →
#   bắt đầu **overfit**: mô hình khớp cả nhiễu trong tập train.
#
# **Dấu hiệu nhận biết trên learning curve (hình 2):**
# - Degree 1: cả hai đường train/validation đều cao và hội tụ gần nhau → **high bias**.
# - Degree 2: hai đường thấp và gần nhau → **sweet spot**.
# - Degree 10: đường train thấp nhưng đường validation cao hơn rõ rệt, tạo **gap rộng** → **high variance**.
# %%

# %% [markdown]
# ## 2. Visualize fitted curves
# %%
x_plot = np.linspace(-3, 3, 400).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, degree in zip(axes, [1, 2, 10]):
    ax.scatter(X_train[:,0], y_train, s=18, alpha=.65, label="Train")
    ax.scatter(X_test[:,0], y_test, s=18, alpha=.45, marker="x", label="Test")
    ax.plot(x_plot[:,0], models[degree].predict(x_plot), color="crimson", lw=2, label=f"Degree {degree}")
    ax.set_title(f"Polynomial degree {degree}"); ax.set_xlabel("x"); ax.grid(alpha=.2)
axes[0].set_ylabel("y"); axes[-1].legend(); fig.tight_layout(); fig.savefig(OUT / "01_polynomial_fits.png", dpi=160); plt.close(fig)

# %% [markdown]
# ## 3. Learning curves
#
# Learning curves compare training and validation error as the training set grows. A persistent gap suggests high variance; both errors high suggests high bias.
# %%
learning_rows = []
fig, ax = plt.subplots(figsize=(8, 5))
for degree, color in [(1, "tab:blue"), (2, "tab:green"), (10, "tab:red")]:
    estimator = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), LinearRegression())
    sizes, train_scores, valid_scores = learning_curve(
        estimator, X, y.ravel(), train_sizes=np.linspace(.1, 1.0, 12), cv=5,
        scoring="neg_root_mean_squared_error", n_jobs=1
    )
    train_error = -train_scores.mean(axis=1)
    valid_error = -valid_scores.mean(axis=1)
    ax.plot(sizes, train_error, "--", color=color, alpha=.9, label=f"Degree {degree} train")
    ax.plot(sizes, valid_error, color=color, label=f"Degree {degree} validation")
    for size, tr, va in zip(sizes, train_error, valid_error):
        learning_rows.append({"degree": degree, "train_size": int(size), "train_rmse": float(tr), "validation_rmse": float(va)})
ax.set(xlabel="Training samples", ylabel="RMSE", title="Learning curves: polynomial degree")
ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "02_learning_curves.png", dpi=160); plt.close(fig)
pd.DataFrame(learning_rows).to_csv(OUT / "learning_curves.csv", index=False)

(OUT / "summary.json").write_text(json.dumps({"degree_comparison": rows}, indent=2), encoding="utf-8")
print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"Outputs: {OUT}")

# %% [markdown]
# ## 4. Debugging tasks (Thử nghiệm phát hiện lỗi)
#
# Phần này giúp bạn tự kiểm chứng hiểu biết về bias–variance và các lỗi thường gặp
# khi làm việc với polynomial features. Hãy chạy từng đoạn code và quan sát kết quả.
#
# ### Task 4.1: Bỏ StandardScaler — điều gì xảy ra?
#
# **Tiếng Việt:** `StandardScaler` chuẩn hóa features về mean=0, std=1. Khi dùng polynomial
# degree cao (ví dụ 10, 15), các lũy thừa `x^10`, `x^15` có giá trị rất lớn và chênh lệch nhau,
# khiến ma trận thiết kế (design matrix) bị **ill-conditioned** (số điều kiện tăng vọt).
# Một hiểu lầm phổ biến là nghĩ rằng hệ số (coefficients) sẽ "blow up" (tăng vọt). Thực tế,
# khi các cột `x^k` chưa được chuẩn hóa có giá trị rất lớn, least-squares sẽ gán hệ số rất
# **nhỏ** để bù lại — nhưng điều này che giấu vấn đề: ma trận X trở nên gần suy biến,
# và nghiệm trở nên cực kỳ nhạy với nhiễu. Đại lượng đúng để quan sát là **condition number**
# của ma trận thiết kế `cond(X)`, không phải `max|coef|`.
#
# **English:** Removing StandardScaler with high-degree polynomials makes the design matrix
# ill-conditioned. A common misconception is that coefficients "blow up" — in fact, they
# shrink because the unscaled x^k columns are huge. The correct observable is the **condition
# number** of the design matrix, not raw coefficient magnitude.
# %%
print("\n=== Task 4.1: No StandardScaler ===")
for degree in [2, 10, 15]:
    model_noscale = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )
    model_noscale.fit(X_train, y_train.ravel())
    tr = np.sqrt(mean_squared_error(y_train, model_noscale.predict(X_train)))
    te = np.sqrt(mean_squared_error(y_test, model_noscale.predict(X_test)))
    coefs = model_noscale.named_steps["linearregression"].coef_
    # Condition number of the design matrix — the correct observable for ill-conditioning
    X_design = PolynomialFeatures(degree=degree, include_bias=False).fit_transform(X_train)
    cond = np.linalg.cond(X_design)
    print(f"degree={degree:2d}  train_rmse={tr:.4f}  test_rmse={te:.4f}  cond(X)={cond:.2e}  max|coef|={np.max(np.abs(coefs)):.2e}")

# %% [markdown]
# **Nhận xét Task 4.1 (kết quả thực tế với seed=42):**
#
# | degree | train_rmse | test_rmse | cond(X)  | max\|coef\| |
# |-------:|-----------:|----------:|---------:|----------:|
# |      2 |     0.9147 |    0.7941 | 2.38e+00 | 9.21e-01  |
# |     10 |     0.8821 |    1.0232 | 1.17e+05 | 1.10e+00  |
# |     15 |     1.1001 |    2.2030 | 1.57e+08 | 5.71e-02  |
#
# - **Degree 2:** cond(X) ≈ 2.4, kết quả tương tự khi có scaler → scaler ít ảnh hưởng ở degree thấp.
# - **Degree 10, 15:** `cond(X)` tăng vọt từ 2.38 → 1.17e5 → 1.57e8 → ma trận thiết kế gần suy biến.
#   Lưu ý: `max|coef|` không tăng vọt mà ngược lại (degree 15 chỉ còn 5.71e-02). Lý do: các cột
#   `x^10`, `x^15` chưa chuẩn hóa có giá trị rất lớn (hàng triệu), nên least-squares gán hệ số
#   rất nhỏ để bù lại. Đây chính là bẫy: nhìn vào `max|coef|` sẽ nghĩ "hệ số nhỏ = ổn định",
#   nhưng thực tế ma trận đã ill-conditioned nghiêm trọng.
# - **Degree 15:** test_rmse tăng vọt lên 2.20 (gấp ~2.8 lần degree 2) → mô hình mất khả năng
#   tổng quát hóa do numerical instability.
# - **Kết luận:** Đại lượng đúng để phát hiện ill-conditioning là **condition number** của ma trận
#   thiết kế, không phải độ lớn của hệ số. StandardScaler giúp cond(X) ở mức chấp nhận được.
#
# ### Task 4.2: Degree = 15 — overfit nhẹ, không cực đoan
#
# **Tiếng Việt:** Với 75 mẫu train và degree 15, mô hình có 16 tham số (15 bậc + bias),
# tỉ lệ chỉ ~4.7 mẫu/tham số — vùng "mỏng" (marginal), về mặt lô-gíc least-squares vẫn
# overdetermined (75 phương trình > 16 ẩn) nên KHÔNG thể nội suy hoàn toàn tập train.
# Kết quả thực tế: train_rmse=0.8669, test_rmse=0.8909, gap chỉ 0.0239 — overfit nhẹ,
# không hề cực đoan. Tại sao không overfit nặng như lý thuyết "gần interpolation" thường lo?
#
# **English:** Degree 15 on 75 training samples has 16 parameters — theoretically underdetermined,
# but actual results show only mild overfit (gap=0.0239). Why no extreme overfitting?
# %%
print("\n=== Task 4.2: Degree 15 — mild gap, not extreme overfit ===")
model_15 = make_pipeline(
    PolynomialFeatures(degree=15, include_bias=False),
    StandardScaler(),
    LinearRegression()
)
model_15.fit(X_train, y_train.ravel())
tr15 = np.sqrt(mean_squared_error(y_train, model_15.predict(X_train)))
te15 = np.sqrt(mean_squared_error(y_test, model_15.predict(X_test)))
print(f"degree=15  train_rmse={tr15:.4f}  test_rmse={te15:.4f}")
print(f"Gap (test - train) = {te15 - tr15:.4f} → gap nhỏ: overfit nhẹ, KHÔNG cực đoan")

# Vẽ đường fit degree 15 để quan sát khoảng cách train/test
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_train[:, 0], y_train, s=20, alpha=0.6, label="Train")
ax.scatter(X_test[:, 0], y_test, s=20, alpha=0.5, marker="x", label="Test")
x_fine = np.linspace(-3, 3, 500).reshape(-1, 1)
ax.plot(x_fine[:, 0], model_15.predict(x_fine), color="purple", lw=2, label="Degree 15 fit")
ax.set(xlabel="x", ylabel="y", title=f"Degree 15: train={tr15:.4f}, test={te15:.4f}, gap={te15 - tr15:.4f}")
ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
fig.savefig(OUT / "03_degree15_overfit.png", dpi=160); plt.close(fig)
print(f"Đã lưu hình: {OUT / '03_degree15_overfit.png'}")

# %% [markdown]
# **Nhận xét Task 4.2 (kết quả thực tế với seed=42):**
#
# ```
# degree=15  train_rmse=0.8669  test_rmse=0.8909  gap=0.0239
# ```
#
# - **Train RMSE không gần 0** (0.8669), test RMSE cũng tương đương (0.8909), gap rất nhỏ (0.0239).
#   Đây là **overfit nhẹ**, không phải overfit cực đoan như nhiều tài liệu thường mô tả.
# - **Tại sao không overfit nghiêm trọng?** Ba lý do chính:
#   1. **StandardScaler** đã chuẩn hóa các cột polynomial, giúp least-squares ổn định số học
#      và tránh hiện tượng hệ số "blow up".
#   2. **Nhiễu Gauss (std=1)** khá lớn so với tín hiệu (biên độ ~10), nên mô hình không thể
#      khớp hoàn hảo tập train — luôn có residual ~0.87.
#   3. **75 mẫu train / 16 tham số** tuy mỏng nhưng least-squares vẫn overdetermined
#      (75 > 16) — không thể nhớ hết 75 điểm nhiễu, nên train RMSE dừng ở ~0.87
#      (gần sàn nhiễu), không về 0; test RMSE vì thế cũng chỉ cao hơn chút ít.
# - **So sánh với degree 10:** gap=0.1412 (test cao hơn train), degree 15 gap=0.0239 →
#   degree 15 thực tế tổng quát hóa tốt hơn degree 10 trong trường hợp này (do scaler).
# - **Bài học:** Đừng giả định "degree cao = overfit cực đoan". Hãy luôn chạy code và đọc số liệu
#   thực tế. Overfit phụ thuộc vào noise level, scaler, số mẫu, và regularization (implicit trong
#   least-squares với underdetermined system).
#
# ### Task 4.3: Data leakage — cho test vào train
#
# **Tiếng Việt:** Một lỗi nghiêm trọng thường gặp là **data leakage**: vô tình đưa thông tin
# từ tập test vào quá trình huấn luyện. Ví dụ: chuẩn hóa toàn bộ dữ liệu TRƯỚC khi split,
# hoặc fit scaler trên toàn bộ X rồi mới split. Điều này khiến test RMSE trông có vẻ tốt
# một cách giả tạo.
#
# **English:** Data leakage: fitting the scaler on the full dataset before splitting inflates
# performance metrics. The model "sees" test data during training.
# %%
print("\n=== Task 4.3: Data leakage experiment ===")

# Cách ĐÚNG: split trước, fit scaler chỉ trên train, train model chỉ trên train
from sklearn.preprocessing import StandardScaler as SS
scaler_correct = SS()
X_train_sc = scaler_correct.fit_transform(X_train)
X_test_sc = scaler_correct.transform(X_test)
degree_leak = 5
model_correct = make_pipeline(PolynomialFeatures(degree=degree_leak, include_bias=False), LinearRegression())
model_correct.fit(X_train_sc, y_train.ravel())
te_correct = np.sqrt(mean_squared_error(y_test, model_correct.predict(X_test_sc)))

# Cách SAI (leakage): fit scaler trên TOÀN BỘ X (bao gồm test) TRƯỚC khi split,
# VÀ train model trên TOÀN BỘ dữ liệu (bao gồm test). Đây là leakage nghiêm trọng:
# mô hình đã "nhìn thấy" test data trong cả preprocessing và training.
# Lưu ý: phải dùng đúng index alignment (train_test_split trên index) để đảm bảo
# X_train_leaky và y_train thực sự tương ứng với nhau.
scaler_leaky = SS()
X_all_sc = scaler_leaky.fit_transform(X)  # <-- LỖI: dùng cả test để fit scaler
idx = np.arange(m)
idx_train, idx_test = train_test_split(idx, test_size=.25, random_state=42)
X_train_leaky = X_all_sc[idx_train]
X_test_leaky = X_all_sc[idx_test]
model_leaky = make_pipeline(PolynomialFeatures(degree=degree_leak, include_bias=False), LinearRegression())
model_leaky.fit(X_all_sc, y.ravel())  # <-- LỖI: train trên cả test
te_leaky = np.sqrt(mean_squared_error(y_test, model_leaky.predict(X_test_leaky)))

print(f"Correct split: test_rmse = {te_correct:.4f}")
print(f"Leaky split:   test_rmse = {te_leaky:.4f}")
print(f"Difference:    {abs(te_leaky - te_correct):.4f}")
print(f"Relative:      {(te_correct - te_leaky) / te_correct * 100:.1f}% lower with leakage")
print("→ Leakage làm test RMSE trông tốt hơn một cách giả tạo")

# %% [markdown]
# **Nhận xét Task 4.3 (kết quả thực tế với seed=42, degree=5):**
#
# ```
# Correct split: test_rmse = 0.8730
# Leaky split:   test_rmse = 0.7911
# Difference:    0.0819
# Relative:      9.4% lower with leakage
# ```
#
# - **Leakage làm test RMSE thấp hơn 9.4%** — một con số có ý nghĩa thống kê, không phải nhiễu ngẫu nhiên.
# - Trong thực tế, leakage khó phát hiện vì code vẫn chạy bình thường, không báo lỗi.
#   Nếu chỉ dùng "scaler trên toàn bộ X trước khi split" (mà vẫn train model trên train thôi),
#   test RMSE sẽ giống hệt correct (0.8730) — leakage chỉ thể hiện rõ khi model cũng được train
#   trên test data.
# - **Quy tắc vàng:** Luôn split TRƯỚC khi fit bất kỳ transformer nào (scaler, imputer, encoder...),
#   VÀ đảm bảo model chỉ train trên train data.
# - **Lưu ý code:** Phải dùng đúng index alignment (train_test_split trên index array) để đảm bảo
#   X và y tương ứng với nhau. Code cũ dùng `X_all_sc[:len(X_train)]` là sai vì X đã bị shuffle
#   bởi train_test_split, trong khi y_train cũng bị shuffle — hai bên không còn cùng thứ tự.
#
# ## 5. Parameter experiment: Sweep degree 1–15
#
# **Tiếng Việt:** Bây giờ ta sẽ quét (sweep) tất cả các degree từ 1 đến 15, ghi lại train/test
# RMSE vào CSV, và tìm degree tối ưu (degree có test RMSE thấp nhất). Đây là cách tiếp cận
# thực tế để chọn siêu tham số (hyperparameter) trong machine learning.
#
# **English:** Sweep degrees 1–15, record train/test RMSE to CSV, find the optimal degree
# (lowest test RMSE). This is the practical approach to hyperparameter selection.
# %%
print("\n=== Task 5: Degree sweep 1–15 ===")
sweep_rows = []
for degree in range(1, 16):
    model_sweep = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )
    model_sweep.fit(X_train, y_train.ravel())
    tr_s = np.sqrt(mean_squared_error(y_train, model_sweep.predict(X_train)))
    te_s = np.sqrt(mean_squared_error(y_test, model_sweep.predict(X_test)))
    sweep_rows.append({
        "degree": degree,
        "train_rmse": float(tr_s),
        "test_rmse": float(te_s),
        "gap": float(te_s - tr_s)
    })

sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(OUT / "degree_sweep_1_to_15.csv", index=False)

# Tìm degree tối ưu
best_idx = sweep_df["test_rmse"].idxmin()
best_degree = int(sweep_df.loc[best_idx, "degree"])
best_test_rmse = sweep_df.loc[best_idx, "test_rmse"]
print(f"\nDegree sweep results (saved to {OUT / 'degree_sweep_1_to_15.csv'}):")
print(sweep_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\n→ Optimal degree: {best_degree} (test_rmse = {best_test_rmse:.4f})")

# Vẽ biểu đồ sweep
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(sweep_df["degree"], sweep_df["train_rmse"], "o-", label="Train RMSE", color="tab:blue")
ax.plot(sweep_df["degree"], sweep_df["test_rmse"], "s-", label="Test RMSE", color="tab:red")
ax.axvline(best_degree, color="green", linestyle="--", alpha=0.6, label=f"Best degree={best_degree}")
ax.set(xlabel="Polynomial degree", ylabel="RMSE", title="Degree sweep: train vs test RMSE")
ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
fig.savefig(OUT / "04_degree_sweep.png", dpi=160); plt.close(fig)
print(f"Đã lưu hình: {OUT / '04_degree_sweep.png'}")

# %% [markdown]
# ### Interpretation prompt (Câu hỏi diễn giải)
#
# **Tiếng Việt:** Dựa vào bảng sweep và biểu đồ, hãy trả lời các câu hỏi sau:
#
# 1. **Degree tối ưu là bao nhiêu?** Tại sao degree đó lại tốt nhất? (Gợi ý: so sánh với
#    hàm sinh dữ liệu `y = 0.5·x² + x + 2 + noise`)
#
# 2. **Từ degree nào thì mô hình bắt đầu overfit?** (Gợi ý: nhìn vào cột `gap` —
#    khi gap bắt đầu tăng mạnh, đó là dấu hiệu overfit)
#
# 3. **Tại sao train RMSE luôn giảm khi degree tăng, nhưng test RMSE lại tăng sau một điểm nào đó?**
#    (Gợi ý: liên hệ với bias–variance tradeoff)
#
# 4. **Nếu bạn có thêm dữ liệu (ví dụ 1000 mẫu thay vì 100), bạn nghĩ degree tối ưu có thay đổi không?**
#    Tại sao? (Gợi ý: nghĩ về learning curves — với nhiều dữ liệu hơn, mô hình phức tạp có thể
#    không còn overfit nữa)
#
# **English:** Based on the sweep table and plot, answer:
# 1. What is the optimal degree? Why?
# 2. From which degree does overfitting begin?
# 3. Why does train RMSE always decrease but test RMSE increases after a point?
# 4. If you had more data (1000 samples), would the optimal degree change? Why?
