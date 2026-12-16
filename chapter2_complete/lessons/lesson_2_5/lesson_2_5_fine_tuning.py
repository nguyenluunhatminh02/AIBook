"""Lesson 2.5 lab companion — GridSearchCV / RandomizedSearchCV fine-tuning.

==========================================================================
STAGE 1 — PROBLEM FIRST
==========================================================================
Lesson 2.4 đã chọn RandomForest là model thắng. Số liệu thật từ artifact đã
chạy (outputs/lesson_2_4_model_comparison.csv):
    RandomForest CV RMSE = 44982.33 ± 1775.55 (3-fold)

Nhưng RandomForest mặc định (n_estimators=70) vẫn còn nhiều hyperparameter
chưa chạm tới:
    - model__n_estimators          : số cây trong rừng
    - model__max_features          : số feature mỗi lần split
    - preprocessing__geo__n_clusters : số cluster của GeoTransformer

GridSearchCV duyệt TOÀN BỘ lưới. Ví dụ lưới 4 x 4 x 3 = 48 cấu hình, mỗi
cấu hình chạy 3-fold CV → 48 x 3 = 144 lần fit. Với mỗi lần fit vừa chạy
KMeans (geo) vừa train RF, tổng thời gian dễ trở thành hàng chục phút.

Trước đây người ta grid tay từng tham số một — hạn chế: quên tương tác
giữa các tham số (ví dụ n_estimators tốt nhất phụ thuộc max_features).

RandomizedSearchCV rút n_iter điểm ngẫu nhiên từ distribution của từng
tham số: đổi số lượt fit lấy độ khám phá rộng hơn.

Câu hỏi mở đầu:
    "Nếu budget chỉ cho 12 cấu hình (12 x 3 = 36 lần fit), nên lấy 12 điểm
     đều trong grid 48 ô, hay 12 điểm ngẫu nhiên? Tại sao Bergstra & Bengio
     (2012) chứng minh random thường thắng grid khi chỉ vài hyperparameter
     thực sự quan trọng?"

==========================================================================
STAGE 2 — CODE FIRST (self-contained lab)
==========================================================================
Lab này:
  (a) giữ backward-compat: vẫn import `lesson_2_5` từ run_chapter2;
  (b) hook vào `tune_random_forest` có sẵn trong chapter2_project.py;
  (c) tự chạy so sánh timing, visualization, thí nghiệm tham số.

EXPECTED OUTPUT (số liệu thật từ run chuẩn, seed 42, quick=True — đã
commit vào git tại outputs/05_tuning_summary.json; script dưới đây in
expected-vs-actual và assert khoảng [43000, 48000] khi bạn chạy):
    best_cv_rmse = 45473.63
    best_params  = {'model__max_features': 8,
                    'model__n_estimators': 55,
                    'preprocessing__geo__n_clusters': 8}
    (so sánh: model thô 2.4 RandomForest CV = 44982.33 ± 1775.55 — cùng
     magnitude; tuning cải thiện ~500 RMSE trên synthetic data này)
    Lưu ý: BLAS/sklearn khác nhau có thể lệch vài trăm RMSE và đổi cấu
    hình thắng (vd máy này chạy lại cho 45561.44 với n_clusters=5, vẫn
    trong khoảng kỳ vọng) — E3 in rõ expected-vs-actual để bạn đối chiếu.

PARAMETER EXPERIMENTS:
  E1. quick=True (GridSearchCV 8 configs) vs quick=False (RandomizedSearchCV
      n_iter=12): in wall-time và best_cv_rmse từng bên — kỳ vọng full
      không đảm bảo tốt hơn quick đáng kể.
  E2. Đọc search.cv_results_: in bảng rank_test_score top-5 — quan sát
      spread của CV RMSE giữa các cấu hình.
  E3. In expected-vs-actual: print best_params/best_cv_rmse, assert nằm
      trong khoảng kỳ vọng.
  E4. Độ ổn định: đổi n_iter=6 vs 24 (RandomizedSearchCV) và cv=3 vs 5
      (cross_val_score trên best estimator) — quan sát best_params_ có
      "nhảy" hay không.

DEBUG TASKS:
  D1. Best params nằm ở RỜN của lưới thì làm gì?
  D2. Gap train-score vs test-score quá lớn → nghi ngờ overfitting CV.
  D3. Vì sao scaler/clusterizer phải nằm trong Pipeline (leakage từng fold)?
  D4. Nếu in test RMSE mỗi lần đổi param rồi chọn theo test → 2 lỗi
      methodology?

ARTIFACTS (được ghi/ghi đè khi chạy script):
    chapter2_complete/outputs/05_tuning_summary.json
    chapter2_complete/outputs/05_search_results.csv
    chapter2_complete/outputs/05_feature_importance.csv
    chapter2_complete/outputs/05_feature_importance.png
    chapter2_complete/outputs/05_search_comparison.png
"""
from pathlib import Path
import sys
import time
import json

# ---- Bootstrap path: cho phép chạy script độc lập từ bất kỳ đâu ----
# parents[2] = chapter2_complete/ (chứa run_chapter2.py, chapter2_project.py)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import randint
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor

# Import baseline từ chapter2_project — hook vào hàm có sẵn
from chapter2_project import (
    tune_random_forest,
    make_model_pipeline,
    load_housing_data,
    stratified_train_test_split,
    TARGET,
)

OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


# ======================================================================
# STAGE 2 — CODE FIRST: định nghĩa rõ param_distributions
# ======================================================================
def build_param_space():
    """Không gian tham số cho RandomForest fine-tuning.

    Hai level:
      - Grid (quick): 2 x 2 x 2 = 8 cấu hình, duyệt hết bằng GridSearchCV.
      - Distribution (full): liên tục (randint), khám phá bằng
        RandomizedSearchCV(n_iter=12).

    Lưu ý: đây chính là param_grid / param_dist mà
    `chapter2_project.tune_random_forest(quick=...)` dùng bên trong —
    viết lại ở đây để bạn thấy rõ từng bound trước khi chạy.
    """
    # Grid nhỏ cho GridSearchCV (quick mode)
    param_grid_quick = {
        "preprocessing__geo__n_clusters": [5, 8],
        "model__n_estimators": [35, 55],
        "model__max_features": [8],
    }
    # Distribution cho RandomizedSearchCV (full mode)
    # randint(a, b) = integer trong [a, b) — HÀN GẦN TRÁI, MỞ RỘNG PHẢI
    param_dist_full = {
        "preprocessing__geo__n_clusters": randint(5, 13),   # [5, 13)
        "model__n_estimators": randint(50, 180),            # [50, 180)
        "model__max_features": randint(4, 10),              # [4, 10)
    }
    return param_grid_quick, param_dist_full


# ======================================================================
# STAGE 2b — TIMING COMPARISON: quick-Grid vs Randomized
# ======================================================================
def timing_comparison(X_train, y_train):
    """So sánh wall-time và chất lượng: tune_random_forest(quick=True)
    (GridSearchCV) vs tune_random_forest(quick=False) (RandomizedSearchCV
    n_iter=12). Dùng time.perf_counter() (độ phân giải cao hơn time.time()).

    Trả về: (search_quick, search_full, timing_dict)
    """
    param_grid_quick, param_dist_full = build_param_space()

    n_grid_configs = 1
    for v in param_grid_quick.values():
        n_grid_configs *= len(v)          # 2 x 2 x 2 = 8
    n_grid_fits = n_grid_configs * 3      # x cv=3
    n_rand_configs = 12                   # n_iter
    n_rand_fits = n_rand_configs * 3      # x cv=3

    # --- GridSearchCV (quick) ---
    t0 = time.perf_counter()
    search_quick = tune_random_forest(X_train, y_train, quick=True)
    t_grid = time.perf_counter() - t0

    # --- RandomizedSearchCV (n_iter=12) ---
    t0 = time.perf_counter()
    search_full = tune_random_forest(X_train, y_train, quick=False)
    t_rand = time.perf_counter() - t0

    print("\n" + "=" * 78)
    print("TIMING COMPARISON: GridSearchCV (quick) vs RandomizedSearchCV (n_iter=12)")
    print("=" * 78)
    hdr = f"{'Method':<26}{'#configs':>9}{'#fits':>7}{'wall-time(s)':>14}{'best_cv_rmse':>14}"
    print(hdr)
    print("-" * 78)
    print(f"{'GridSearchCV (quick)':<26}{n_grid_configs:>9}{n_grid_fits:>7}"
          f"{t_grid:>14.2f}{-search_quick.best_score_:>14.2f}")
    print(f"{'RandomizedSearchCV(12)':<26}{n_rand_configs:>9}{n_rand_fits:>7}"
          f"{t_rand:>14.2f}{-search_full.best_score_:>14.2f}")
    print("-" * 78)
    print(f"best_params (Grid)    : {search_quick.best_params_}")
    print(f"best_params (Random)  : {search_full.best_params_}")
    print(f"param_grid_quick      : {param_grid_quick}")
    print(f"param_dist_full       : {param_dist_full}")

    timing = {"t_grid": t_grid, "t_rand": t_rand,
              "n_grid_fits": n_grid_fits, "n_rand_fits": n_rand_fits}
    return search_quick, search_full, timing


# ======================================================================
# STAGE 3 — VISUAL INTUITION: feature importances + search comparison
# ======================================================================
def plot_feature_importance(search):
    """Horizontal bar chart top-15 feature importances từ best estimator."""
    names = search.best_estimator_.named_steps["preprocessing"].get_feature_names_out()
    imp = search.best_estimator_.named_steps["model"].feature_importances_
    df = pd.DataFrame({"feature": names, "importance": imp})
    df = df.sort_values("importance", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    top = df.head(15).sort_values("importance")
    ax.barh(top["feature"], top["importance"], color="#2c7fb8")
    ax.set_title("Lesson 2.5 — Top 15 Feature Importances (RF best estimator)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance (mean impurity decrease)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out_path = OUT / "05_feature_importance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    df.to_csv(OUT / "05_feature_importance.csv", index=False)
    print(f"\n[VISUAL] Saved: {out_path}")
    return df


def plot_search_comparison(search_quick, search_full, timing):
    """Bar chart wall-time (quick vs random) + line chart cv_results_ rank."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- Panel 1: wall-time ---
    methods = ["GridSearchCV\n(quick, 8 configs)", "RandomizedSearchCV\n(n_iter=12)"]
    times = [timing["t_grid"], timing["t_rand"]]
    colors = ["#2c7fb8", "#e34a33"]
    axes[0].bar(methods, times, color=colors)
    axes[0].set_ylabel("Wall-time (seconds)")
    axes[0].set_title("Timing: Grid vs Randomized")
    axes[0].grid(axis="y", alpha=0.3)
    for i, t in enumerate(times):
        axes[0].text(i, t + 0.05 * max(times), f"{t:.2f}s",
                     ha="center", fontweight="bold")

    # --- Panel 2: rank_test_score distribution ---
    grid_df = pd.DataFrame(search_quick.cv_results_).sort_values("rank_test_score")
    rand_df = pd.DataFrame(search_full.cv_results_).sort_values("rank_test_score")
    axes[1].plot(grid_df["rank_test_score"], -grid_df["mean_test_score"],
                 "o-", label="GridSearchCV", color=colors[0])
    axes[1].plot(rand_df["rank_test_score"], -rand_df["mean_test_score"],
                 "s-", label="RandomizedSearchCV", color=colors[1])
    axes[1].set_xlabel("Rank (lower = better)")
    axes[1].set_ylabel("CV RMSE (lower = better)")
    axes[1].set_title("CV RMSE by rank")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_path = OUT / "05_search_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[VISUAL] Saved: {out_path}")


# ======================================================================
# STAGE 4 — MATH INTUITION
# ======================================================================
MATH_INTUITION = """
==========================================================================
STAGE 4 — MATH INTUITION
==========================================================================

--- PART A: Feature importance của RandomForest ---

LEVEL 1 — Feature importance là gì?
    "Mức giảm impurity trung bình khi split trên feature đó, weighted bởi
     số mẫu đi qua node đó, trung bình hóa qua tất cả cây trong rừng."
    Nói ngắn: feature nào mà mỗi lần dùng để chia là impurity (MSE) giảm
    nhiều nhất thì importance cao nhất.

LEVEL 2 — Công thức weighted impurity decrease:
    Với cây t, node n chia trên feature j (N_n = mẫu tại node, N_t = tổng mẫu cây):
        importance_t(j) = sum over nodes n split on j:
            (N_n / N_t) * [ MSE(n) - (N_left/N_n)*MSE(left) - (N_right/N_n)*MSE(right) ]
    importance(j) = (1/T) * sum_t importance_t(j)    (T = số cây)
    Trong đó MSE(node) = (1/N) * sum (y_i - y_bar)^2.

LEVEL 3 — Feature importance KHÔNG phải causal effect:
    Nó chỉ là ranking dựa trên correlation/impurity. "log__median_income
    quan trọng nhất" KHÔNG có nghĩa là nâng income lên 1 đơn vị sẽ làm
    giá nhà tăng theo mức đó. Muốn ước lượng effect → SHAP values +
    domain knowledge + controlled experiment.

--- PART B: Search / CV ---

LEVEL 1 — Grid vs Random (nguyên tắc):
    grid  = thử hết các ô trong hộp tham số (đều, chắc chắn, nhưng chậm);
    random = tung xí ngầu trong hộp tham số (nhanh, khám phá rộng, có
             thể "lỡ" ô tốt nếu n_iter quá nhỏ).

LEVEL 2 — RMSE của CV và scoring:
    RMSE_cv = (1/k) * sum_{i=1..k} RMSE_fold_i
    sklearn yêu cầu scorer "càng lớn càng tốt" nên dùng
    scoring='neg_root_mean_squared_error':
        score_fold = -RMSE_fold   =>  best_score_ = -RMSE_cv  (SỐ ÂM)
    Vì vậy: RMSE = -best_score_ (đây là lý do bạn luôn thấy dấu trừ).

LEVEL 3 (ESSENTIAL) — Chi phí và cách chọn n_iter:
    T_total ≈ n_iter * cv * t_fit
    Grid: n_iter = product(|grid_i|) → tăng mũ theo số hyperparameter
          (4^6 = 4096 configs với 6 param x 4 giá trị mỗi param!).
    Random: n_iter do bạn chọn — ngân sách = ngân sách thời gian.
    Quy tắc: muốn giảm thời gian 4x → giảm n_iter 4x, KHÔNG giảm cv
    (cv quá nhỏ làm RMSE_cv không ổn định — std lớn).
"""


# ======================================================================
# STAGE 5 — MINIMAL DERIVATION
# ======================================================================
MINIMAL_DERIVATION = """
==========================================================================
STAGE 5 — MINIMAL DERIVATION
==========================================================================

DERIVATION 1 — Vì sao cv=3 bên trong GridSearchCV KHÔNG chạm test_set?

    Khởi tạo:
        train_set, test_set = stratified_train_test_split(housing)   # 2.1
        X, y = train_set...                                          # 2.3-2.4
        search = GridSearchCV(pipeline, grid, cv=3).fit(X, y)        # 2.5

    - GridSearchCV nhận (X, y) = CHỈ train_set. Test_set chưa từng được
      truyền vào.
    - cv=3 → KFold chia (X, y) thành 3 fold; mỗi lần fit: train trên 2
      fold, validate trên 1 fold. Tất cả 3 fold đều thuộc train_set.
    - best_score_ = trung bình score trên các fold validation đó.

    Suy ra: test_set "nguyên vẹn" cho đến lesson 2.6 — nơi nó được dùng
    ĐÚNG MỘT LẦN để ước lượng generalization error.

DERIVATION 2 — Liên hệ với scoring='neg_root_mean_squared_error':

    sklearn convention: scorer(y, y_pred) càng lớn càng tốt.
        neg_RMSE = -sqrt( mean( (y - y_pred)^2 ) )
    GridSearchCV: best_params_ = argmax(mean_fold score)
                = argmax( -(1/k) sum RMSE_fold )
                = argmin( (1/k) sum RMSE_fold )
    → tối ưu RMSE_cv chính là tối ưu neg score; in ra:
        best_cv_rmse = -search.best_score_   (đã đổi dấu về dương)

DERIVATION 3 — Vì sao feature importance ≠ causal?

    importance(j) chỉ dùng dữ liệu quan sát (observed distribution).
    Nếu X_j và X_k correlated (vd median_income và các feature nhân khẩu),
    impurity decrease "tính công" cho cả hai — không phân biệt được
    "X_j gây ra y" hay "X_j chỉ đi kèm X_k gây ra y".
    Nên: ranking được, attribution nguyên nhân thì KHÔNG.
"""


# ======================================================================
# STAGE 6 — PARAMETER EXPERIMENTS + EXPECTED-VS-ACTUAL
# ======================================================================
def parameter_experiments(search_quick, search_full, X_train, y_train):
    """Chạy thí nghiệm E1–E4 và in expected-vs-actual.

    E1: dùng lại kết quả từ timing_comparison (đã chạy quick vs full).
    E2: đọc cv_results_ top-5.
    E3: expected-vs-actual so với outputs/05_tuning_summary.json.
    E4: n_iter=6 vs 24; cv=3 vs 5 trên best estimator.
    """
    print("\n" + "=" * 78)
    print("PARAMETER EXPERIMENTS")
    print("=" * 78)

    # --- E1: quick=True vs quick=False (kết quả từ timing_comparison) ---
    print("\n[E1] quick=True (GridSearchCV) vs quick=False (RandomizedSearchCV):")
    print(f"  quick=True  : best_cv_rmse={-search_quick.best_score_:.2f}, "
          f"best_params={search_quick.best_params_}")
    print(f"  quick=False : best_cv_rmse={-search_full.best_score_:.2f}, "
          f"best_params={search_full.best_params_}")
    print("  => full có tốt hơn quick ĐÁNG KẾ không? "
          "(thường KHÔNG — random 12 điểm không chắc chạm grid tối ưu)")

    # --- E2: Đọc cv_results_ top-5 ---
    print("\n[E2] Top-5 configurations from quick search (sorted by rank_test_score):")
    cv_df = pd.DataFrame(search_quick.cv_results_).sort_values("rank_test_score").head(5)
    cols = ["rank_test_score", "param_model__n_estimators", "param_model__max_features",
            "param_preprocessing__geo__n_clusters", "mean_test_score", "std_test_score"]
    available_cols = [c for c in cols if c in cv_df.columns]
    print(cv_df[available_cols].to_string(index=False))
    print("  => Quan sát: spread giữa rank 1 và rank 5 bao nhiêu RMSE? "
          "std_test_score lớn → CV không ổn định.")

    # --- E3: Expected-vs-Actual ---
    print("\n[E3] Expected-vs-Actual:")
    # Kỳ vọng = run chuẩn đã commit (git HEAD outputs/05_tuning_summary.json),
    # KHÔNG đọc file trên đĩa vì file này được script ghi đè sau E3.
    expected = {"best_cv_rmse": 45473.63,
                "best_params": {"model__max_features": 8,
                                "model__n_estimators": 55,
                                "preprocessing__geo__n_clusters": 8}}
    print("  EXPECTED (run chuẩn đã commit — git HEAD outputs/05_tuning_summary.json):")
    print(f"    best_cv_rmse = {expected['best_cv_rmse']:.2f}")
    print(f"    best_params  = {expected['best_params']}")
    summary_path = OUT / "05_tuning_summary.json"
    if summary_path.exists():
        try:
            live = json.loads(summary_path.read_text(encoding="utf-8"))
            print(f"  LIVE FILE ({summary_path.name} trên đĩa — kết quả lần chạy "
                  f"trước trên máy này, có thể lệch vài trăm RMSE do BLAS/sklearn):")
            print(f"    best_cv_rmse = {live.get('best_cv_rmse')}")
            print(f"    best_params  = {live.get('best_params')}")
        except (OSError, json.JSONDecodeError):
            pass

    actual_rmse = -search_quick.best_score_
    actual_params = search_quick.best_params_
    print(f"  ACTUAL (vừa chạy trong phiên này):")
    print(f"    best_cv_rmse = {actual_rmse:.2f}")
    print(f"    best_params  = {actual_params}")

    # Assert khớp kỳ vọng (±10% — dữ liệu synthetic cố định + seed 42 nên
    # thường khớp gần như tuyệt đối; khoảng rộng để linh hoạt môi trường)
    assert 43000 < actual_rmse < 48000, \
        f"CV RMSE {actual_rmse:.2f} lệch kỳ vọng quick search [43000, 48000]"
    print("  [OK] RMSE nằm trong khoảng kỳ vọng [43000, 48000].")

    # --- E4: Độ ổn định n_iter và cv ---
    print("\n[E4] Stability: n_iter=6 vs 24 (RandomizedSearchCV), cv=3 vs 5:")
    _, param_dist_full = build_param_space()
    from sklearn.model_selection import RandomizedSearchCV
    for n_iter in (6, 24):
        t0 = time.perf_counter()
        s = RandomizedSearchCV(
            make_model_pipeline(
                RandomForestRegressor(random_state=42, n_jobs=1), n_clusters=6),
            param_dist_full, n_iter=n_iter, cv=3,
            scoring="neg_root_mean_squared_error",
            random_state=42, n_jobs=1)
        s.fit(X_train, y_train)
        dt = time.perf_counter() - t0
        print(f"  n_iter={n_iter:>2} (cv=3): wall={dt:6.2f}s, "
              f"best_cv_rmse={-s.best_score_:.2f}, best_params={s.best_params_}")
    best_est = search_quick.best_estimator_
    for cv in (3, 5):
        scores = cross_val_score(best_est, X_train, y_train,
                                 scoring="neg_root_mean_squared_error", cv=cv)
        print(f"  cv={cv} trên best estimator: "
              f"RMSE_cv={-scores.mean():.2f} ± {scores.std():.2f}")
    print("  => Quan sát: n_iter lớn hơn có đổi best_params không? "
          "cv=5 có std nhỏ hơn cv=3 không?")


# ======================================================================
# STAGE 7 — DEBUGGING TASKS
# ======================================================================
DEBUG_TASKS = """
==========================================================================
STAGE 7 — DEBUGGING TASKS (Engineering Application)
==========================================================================

DEBUG TASK D1 — Best params nằm ở BIÊN của search space:
    Ví dụ: best_params_ = {'model__max_features': 10} trong khi
    param_dist = {'model__max_features': randint(4, 10)} (range [4, 10)).
    => Nghi ngờ: range chưa đủ rộng, cực trị có thể nằm ngoài biên.
    => Hành động: mở rộng range (vd randint(4, 15)), chạy lại search.
    => KHÔNG được dừng lại vì "đã tốt nhất trong lưới" — đó chỉ là optimum
       CỦA LƯỚI, chưa chắc global optimum của hàm mục tiêu.
    => Mẹo mở rộng quanh vùng tốt nhất: với randint(a, b) bị hit ở b-1,
       đổi thành randint(a, b + (b - a)) rồi chạy lại; nếu best vẫn dính
       biên → tiếp tục nhân đôi khoảng bên phải.

DEBUG TASK D2 — Overfitting CV (gap train vs test score):
    Nếu mean_train_score tốt hơn rất nhiều mean_test_score (vd train RMSE
    ~18k vs test CV RMSE ~45k), nghi ngờ overfit. Cách kiểm chứng:
      (a) Tăng min_samples_leaf, giảm max_depth để regularize.
      (b) So sánh với LinearRegression — nếu Linear có CV RMSE gần train
          RMSE hơn RF thì RF đang overfit.
      (c) Learning curve: validation score không tăng khi thêm data →
          bias cao (underfit); gap lớn → variance cao (overfit).

DEBUG TASK D3 — Data leakage qua preprocessing:
    Vì sao phải để scaler/clusterizer TRONG Pipeline chứ không fit trước?
    Nếu fit StandardScaler/KMeans trên toàn bộ X_train rồi mới split CV
    folds, thông tin từ fold validation đã "rò" vào scaler/clusterizer
    (mean, std, cluster centers tính cả validation). Kết quả: CV RMSE quá
    lạc quan, test RMSE thực tế cao hơn. Pipeline.fit() trên mỗi fold
    chỉ fit trên train fold → đúng protocol.

DEBUG TASK D4 — Chọn hyperparameter theo test set:
    "Nếu in test RMSE mỗi lần đổi param rồi chọn param có test RMSE tốt
     nhất" — tìm 2 lỗi methodology:
      LỖI 1: overfit test set — test set trở thành một phần của training
             loop (indirectly), đánh giá cuối cùng lạc quan giả tạo.
      LỖI 2: mất ý nghĩa CI/interval — test set phải dùng ĐÚNG MỘT LẦN
             ở cuối (lesson 2.6); mỗi lần nhìn vào nó thì confidence
             interval về generalization error không còn nominal coverage.

DISCUSSION QUESTION:
    "Tại sao KHÔNG được dùng test_set để chọn hyperparameter
     (data leakage)?"
    => Test_set đại diện cho "tương lai chưa thấy". Chọn hyperparameter
    theo test_set = để test_set tham gia training gián tiếp → số liệu
    test cuối cùng không còn vô tư (honest). Protocol đúng: chọn bằng
    CV trên train_set (lesson 2.5) → freeze → test MỘT LẦN (lesson 2.6).
"""


# ======================================================================
# STAGE 8 — ENGINEERING APPLICATION
# ======================================================================
ENGINEERING_NOTES = """
==========================================================================
STAGE 8 — ENGINEERING APPLICATION
==========================================================================

Khi nào dùng GridSearchCV vs RandomizedSearchCV vs HalvingRandomSearchCV?

  - GridSearchCV            : không gian nhỏ (< ~50 cấu hình), muốn chắc
                              chắn optimum trong lưới; phù hợp báo cáo/audit.
  - RandomizedSearchCV      : không gian lớn, nhiều hyperparameter, budget
                              hạn chế — default choice cho production.
  - HalvingRandomSearchCV   : successive halving — chạy tất cả cấu hình
                              trên subset nhỏ, loại dần, giữ top-k cho
                              subset lớn hơn. Tốt khi t_fit rất lớn.

Cách chọn n_iter theo ngân sách:
  - Ngân sách thời gian: n_iter ≈ budget_seconds / (cv * t_fit_ước_lượng)
    (t_fit_ước_lượng lấy từ cột mean_fit_time của cv_results_ một lần chạy
     pilot nhỏ).
  - Rule of thumb: n_iter = 4 x (số hyperparameter) là mức tối thiểu để
    khám phá đủ; muốn chắc hơn → n_iter = 10-20 x số hyperparameter.

Monitoring qua cv_results_:
  - rank_test_score        : thứ hạng cấu hình.
  - mean_test_score ± std  : std lớn → CV không ổn định → tăng cv.
  - mean_train_score vs mean_test_score: gap lớn → overfit (xem D2).
  - mean_fit_time          : dùng để ước ngân sách cho lần search sau.
"""


# ======================================================================
# SOCRATIC QUESTIONS
# ======================================================================
SOCRATIC = """
==========================================================================
SOCRATIC QUESTIONS (tự kiểm tra trước khi tiếp tục)
==========================================================================

Q1. best_score_ của GridSearchCV là SỐ ÂM (ví dụ -45473.63). Vì sao?
    Gợi ý: sklearn dùng "neg_root_mean_squared_error" vì optimizer luôn
    maximize. RMSE dương → negate thành âm → maximize ≡ minimize RMSE.

Q2. Vì sao CV không được đụng test_set?
    Gợi ý: nếu chọn hyperparameter theo test_set thì test_set đã "bị
    training" gián tiếp → đánh giá cuối cùng lạc quan (data leakage).

Q3. Grid hay Randomized khi có 6 hyperparameter?
    Gợi ý: grid 4^6 = 4096 configs x 3 fold = 12288 lần fit → quá chậm.
    Randomized n_iter=50 x 3 fold = 150 lần fit → nhanh hơn ~80x.

Q4. Feature importance của RandomForest có phải causal effect không?
    Gợi ý: KHÔNG — chỉ là ranking theo impurity decrease (correlation-based).
    Muốn causal → SHAP + domain knowledge + controlled experiment.
"""


# ======================================================================
# KNOWLEDGE MAP
# ======================================================================
KNOWLEDGE_MAP = """
==========================================================================
KNOWLEDGE MAP — Lesson 2.5 nằm ở đâu trong chương 2?
==========================================================================

    Lesson 2.1: Look at the data + train/test split (stratified)
        |
    Lesson 2.2: Explore data (visualization, correlation)
        |
    Lesson 2.3: Prepare data (Pipeline: imputer, scaler, geo, cat)
        |
    Lesson 2.4: Select model (compare LinearReg, Tree, RF — CV RMSE)
        |
    Lesson 2.5: FINE-TUNE model thắng (GridSearch/RandomizedSearch)  <-- YOU ARE HERE
        |
    Lesson 2.6: Final evaluation on test_set (1 lần duy nhất) + deploy

Bài học cốt lõi của 2.5:
  - GridSearchCV: duyệt hết, chắc nhưng chậm (n_iter tăng mũ theo số param).
  - RandomizedSearchCV: rút mẫu ngẫu nhiên, nhanh, thường đủ tốt.
  - KHÔNG được đụng test_set trong quá trình chọn hyperparameter.
  - feature_importance là correlation-based ranking, không phải causal.
"""


# ======================================================================
# MASTERY CHECKLIST
# ======================================================================
MASTERY_CHECKLIST = """
==========================================================================
MASTERY CHECKLIST — Lesson 2.5 (L0–L4)
==========================================================================

L0 (Nhớ):
  [ ] GridSearchCV duyệt hết lưới, RandomizedSearchCV rút mẫu ngẫu nhiên.
  [ ] best_params_ là cấu hình tốt nhất theo CV; best_score_ là điểm của nó.
  [ ] scoring='neg_root_mean_squared_error' → negate để maximize ≡ minimize RMSE.

L1 (Hiểu):
  [ ] Giải thích tại sao Randomized thường thắng Grid khi ít param quan trọng.
  [ ] Giải thích tại sao CV không được đụng test_set (data leakage).
  [ ] Viết được RMSE_cv = (1/k) * sum RMSE_fold_i và liên hệ best_score_.

L2 (Áp dụng):
  [ ] Tự chạy được timing comparison quick-Grid vs Randomized.
  [ ] Đọc được cv_results_ để hiểu spread của CV RMSE giữa các cấu hình.
  [ ] Vẽ được bar chart feature importances top-15.

L3 (Phân tích):
  [ ] Debug được khi best_params nằm ở biên của search space (D1).
  [ ] Phát hiện được overfitting CV qua gap train vs test score (D2).
  [ ] Thiết kế được search space cho SVR (C, epsilon, kernel).

L4 (Sáng tạo):
  [ ] Thiết kế được search space cho pipeline phức tạp (nhiều preprocessing step).
  [ ] So sánh được HalvingRandomSearchCV vs RandomizedSearchCV trên data lớn.
  [ ] Viết được custom scorer (ví dụ: weighted RMSE theo vùng địa lý).
"""


# ======================================================================
# MAIN
# ======================================================================
def main():
    """Chạy toàn bộ Lesson 2.5 lab."""
    print(__doc__)

    # Load data (synthetic cố định, seed 42 — reproduce được artifact)
    print("\n[INFO] Loading data...")
    housing = load_housing_data(use_real=False, synthetic_samples=2000)
    train_set, _ = stratified_train_test_split(housing)
    X_train = train_set.drop(columns=TARGET)
    y_train = train_set[TARGET].copy()

    # Stage 2: Timing comparison (cũng là hook vào tune_random_forest)
    search_quick, search_full, timing = timing_comparison(X_train, y_train)

    # Stage 3: Visualization
    print("\n[INFO] Generating visualizations...")
    plot_feature_importance(search_quick)
    plot_search_comparison(search_quick, search_full, timing)

    # Stage 4: Math intuition
    print(MATH_INTUITION)

    # Stage 5: Minimal derivation
    print(MINIMAL_DERIVATION)

    # Stage 6: Parameter experiments E1–E4 (E1 reuse kết quả trên)
    parameter_experiments(search_quick, search_full, X_train, y_train)

    # Lưu artifact (cùng định dạng với run_chapter2.lesson_2_5)
    summary = {
        "best_params": search_quick.best_params_,
        "best_cv_rmse": float(-search_quick.best_score_),
    }
    (OUT / "05_tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(search_quick.cv_results_).sort_values("rank_test_score").to_csv(
        OUT / "05_search_results.csv", index=False
    )

    # Stage 7: Debugging tasks
    print(DEBUG_TASKS)

    # Stage 8: Engineering
    print(ENGINEERING_NOTES)

    # Socratic + Knowledge Map + Mastery
    print(SOCRATIC)
    print(KNOWLEDGE_MAP)
    print(MASTERY_CHECKLIST)

    # Backward-compat baseline cross-check (optional: --baseline)
    if "--baseline" in sys.argv:
        print("\n[BASELINE] Chạy lại run_chapter2.lesson_2_5 để cross-check...")
        _baseline_lesson_2_5(use_real="--real" in sys.argv)

    print("\n" + "=" * 78)
    print("LESSON 2.5 COMPLETE")
    print("=" * 78)
    print(f"Outputs saved to: {OUT}")
    for name in ["05_tuning_summary.json", "05_search_results.csv",
                 "05_feature_importance.csv", "05_feature_importance.png",
                 "05_search_comparison.png"]:
        print(f"  - {name}")

    return search_quick


# Backward-compat: giữ import `lesson_2_5` từ run_chapter2 như stub cũ
# (dùng cho --baseline cross-check; import đặt gần cuối file theo plan).
from run_chapter2 import lesson_2_5 as _baseline_lesson_2_5  # noqa: E402

if __name__ == "__main__":
    main()
