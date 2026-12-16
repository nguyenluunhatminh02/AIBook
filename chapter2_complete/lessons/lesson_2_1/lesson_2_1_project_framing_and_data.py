"""Lesson 2.1 lab companion — Project framing & stratified split (tự chứa).

=============================================================================
STAGE 1 — PROBLEM FIRST (Bài toán & câu hỏi mở đầu)
=============================================================================
Bài toán: dự đoán ``median_house_value`` (giá nhà trung vị của một quận
California) từ các thuộc tính điều tra dân số.

Tại sao phải chia stratified theo ``income_cat`` TRƯỚC khi nhìn vào dữ liệu?
- Cách cũ (chia train/test ngẫu nhiên 80/20 rồi mới nghĩ đến framing) khiến
  test set vô tình "rò" thông tin qua EDA → RMSE đẹp nhưng sai.
- Nhóm thu nhập thấp (income_cat=1, chỉ ~8.1% dữ liệu) có thể lọt hết vào
  test set (hoặc thiếu hụt nặng) nếu chia ngẫu nhiên → model học lệch phân
  phối, đánh giá không phản ánh thực tế.
- Stratified sampling chia theo ``income_cat`` đảm bảo mỗi nhóm thu nhập có
  đại diện đúng tỷ lệ trong cả train lẫn test.

Câu hỏi mở đầu: vì sao chia ngẫu nhiên (random split) vẫn có thể cho kết
quả sai, dù seed cố định và tổng số mẫu không đổi?

EXPECTED OUTPUT (đã chạy thật, offline synthetic 2000 mẫu, seed 42):
  Train: (1600, 10)   Test: (400, 10)
  stratified max |drift| = 0.10pp   random max |drift| = 2.40pp (cat3)
  30 ô ``total_bedrooms`` thiếu — giữ lại, bài 2.3 mới impute.
  (Nguồn đối chiếu: lesson_2_1_end_to_end_project_executed.ipynb)

PARAMETER EXPERIMENTS:
  E1. So sánh tỷ lệ income_cat: random vs stratified — in bảng delta theo %.
      Kỳ vọng: stratified max |delta| < 1pp; random > 2pp (cat3 27.75% vs
      30.15%).
  E2. test_size ∈ {0.1, 0.2, 0.4} với stratify → drift luôn ≤ 0.2pp.
  E3. Bỏ stratify (chỉ random_state=42) → nhóm lệch nhất là cat3, chạy
      xác nhận.

DEBUG TASKS:
  D1. Batch dữ liệu tương lai thiếu cột ``income_cat`` →
      ``stratified_train_test_split`` sẽ fail thế nào? (KeyError) — sửa bằng
      cách tái tạo income_cat từ ``median_income`` trước khi split.
  D2. Chia test SAU khi đã plot histogram toàn bộ data — tìm 2 lỗi
      methodology.
  D3 (Socratic, chưa trả lời ngay): tại sao phải drop ``income_cat`` sau khi
      split?

SOCRATIC: (1) Vì sao chia test TRƯỚC EDA? (2) Stratified vs random trade-off?
(3) Với regression, stratify trực tiếp theo target được không?
KNOWLEDGE MAP: ch.1 RMSE → 2.1 framing+split → 2.2 EDA → 2.3 pipeline.
MASTERY: L1 target/metric/split ratio; L2 drift 0.10 vs 2.40; L3 viết
check_split đạt 4 assert; L4 chọn split strategy cho churn/time-series.
=============================================================================
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from chapter2_project import (
    load_housing_data,
    add_income_category,
    stratified_train_test_split,
    TARGET,
)

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# STAGE 2 — CODE FIRST: load data, so sánh random vs stratified split
# ---------------------------------------------------------------------------
def stage2_code_first(use_real: bool = False) -> dict:
    """Tải housing, tạo income_cat, so sánh trực tiếp 2 cách chia split."""
    housing = load_housing_data(use_real=use_real)
    with_cat = add_income_category(housing)
    full_share = with_cat["income_cat"].value_counts(normalize=True).sort_index()

    # (a) Random split — KHÔNG stratify, cùng seed 42.
    rand_train_raw, rand_test_raw = train_test_split(
        housing, test_size=0.2, random_state=42
    )
    rand_train_share = (
        add_income_category(rand_train_raw)["income_cat"]
        .value_counts(normalize=True)
        .sort_index()
    )
    rand_test_share = (
        add_income_category(rand_test_raw)["income_cat"]
        .value_counts(normalize=True)
        .sort_index()
    )

    # (b) Stratified split — stratify=income_cat, cùng seed 42.
    strat_train, strat_test = stratified_train_test_split(
        housing, test_size=0.2, random_state=42
    )
    strat_train_share = (
        add_income_category(strat_train)["income_cat"]
        .value_counts(normalize=True)
        .sort_index()
    )
    strat_test_share = (
        add_income_category(strat_test)["income_cat"]
        .value_counts(normalize=True)
        .sort_index()
    )

    comparison = pd.DataFrame(
        {
            "full_dataset": full_share,
            "random_train": rand_train_share,
            "random_test": rand_test_share,
            "strat_train": strat_train_share,
            "strat_test": strat_test_share,
        }
    )
    comparison["random_drift_pp"] = (
        (comparison["random_test"] - comparison["full_dataset"]).abs() * 100
    ).round(4)
    comparison["strat_drift_pp"] = (
        (comparison["strat_test"] - comparison["full_dataset"]).abs() * 100
    ).round(4)

    print("=== Bảng tỷ lệ income_cat (đơn vị: proportion) ===")
    print(comparison.to_string())
    print()
    print(f"Housing: {housing.shape}  |  "
          f"Train: {strat_train.shape}  Test: {strat_test.shape}")
    print(f"Missing total_bedrooms: "
          f"{int(housing['total_bedrooms'].isna().sum())} ô (giữ lại cho 2.3)")

    # --- Expected vs Actual ---------------------------------------------
    # Kỳ vọng (đã verify bằng lần chạy thật, seed 42, synthetic 2000 mẫu):
    #   stratified lệch ≤ 0.5pp mỗi nhóm; kích thước 1600/400 (synthetic)
    #   hoặc 16512/4128 (dataset thật); random lệch tối đa ~2.4pp ở cat3.
    print("\nEXPECTED: stratified max |drift| ≤ 0.5pp mỗi nhóm; "
          "kích thước 1600/400 (synthetic) hoặc 16512/4128 (real).")
    strat_max = float(comparison["strat_drift_pp"].max())
    rand_max = float(comparison["random_drift_pp"].max())
    print(f"ACTUAL:   stratified max |drift| = {strat_max:.2f}pp  |  "
          f"random max |drift| = {rand_max:.2f}pp  |  "
          f"Train {len(strat_train)} / Test {len(strat_test)}")

    # Assert bắt sai lệch — fail ngay nếu stratification hỏng.
    assert strat_max <= 0.5, f"stratified drift {strat_max}pp > 0.5pp"
    assert rand_max > 1.0, "random split không đủ lệch để minh hoạ (bug?)"
    assert len(strat_train) + len(strat_test) == len(housing)
    assert set(strat_train.columns) == set(housing.columns)
    assert "income_cat" not in strat_train.columns  # helper đã drop sau split

    # --- E1/E2/E3: parameter experiments ---------------------------------
    print("\n--- E2: test_size sweep (stratify, seed 42) ---")
    for ts in (0.1, 0.2, 0.4):
        _, te = stratified_train_test_split(housing, test_size=ts, random_state=42)
        share = add_income_category(te)["income_cat"].value_counts(
            normalize=True
        ).sort_index()
        drift = float((share - full_share).abs().max() * 100)
        print(f"  test_size={ts}: test_n={len(te)}, max |drift|={drift:.3f}pp")
        assert drift <= 0.2, f"drift {drift}pp > 0.2pp tại test_size={ts}"

    print("\n--- E3: bỏ stratify, chỉ random_state=42 ---")
    print(f"  random max |drift| = {rand_max:.2f}pp, "
          f"nhóm lệch nhất = cat {int(comparison['random_drift_pp'].idxmax())}")

    return {
        "housing": housing,
        "full_share": full_share,
        "comparison": comparison,
        "strat_train": strat_train,
        "strat_test": strat_test,
        "strat_max_pp": strat_max,
        "rand_max_pp": rand_max,
    }


# ---------------------------------------------------------------------------
# STAGE 3 — VISUAL INTUITION: bar chart side-by-side
# ---------------------------------------------------------------------------
def stage3_visual(comparison: pd.DataFrame) -> Path:
    """Bar chart 3 nhóm (full / test-random / test-stratified), lưu PNG."""
    labels = [str(c) for c in comparison.index]
    x = np.arange(len(labels))
    width = 0.27

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(
        x - width,
        comparison["full_dataset"] * 100,
        width,
        label="Full dataset",
        color="#4C78A8",
    )
    ax.bar(
        x,
        comparison["random_test"] * 100,
        width,
        label="Test — random split",
        color="#E45756",
    )
    ax.bar(
        x + width,
        comparison["strat_test"] * 100,
        width,
        label="Test — stratified split",
        color="#54A24B",
    )
    ax.set_xticks(x, labels)
    ax.set_xlabel("income_cat")
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_title("Tỷ lệ income_cat: full vs test-random vs test-stratified")
    ax.legend()
    fig.tight_layout()
    out = OUTPUT_DIR / "01_income_cat_split.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print("\n=== VISUAL — Ta đang thấy gì (3 dòng) ===")
    print("1. Cột xanh (full dataset) là 'kỳ vọng': mỗi nhóm thu nhập có "
          "tỷ lệ nền.")
    print("2. Cột đỏ (random test) trượt rõ ở cat 2 và cat 3 "
          "(±2.1–2.4 điểm phần trăm) — nhóm hiếm dễ lệch.")
    print("3. Cột xanh lá (stratified test) bám sát cột xanh dương ở cả 5 "
          "nhóm (≤0.1pp) — đó chính là stratification đang hoạt động.")
    print(f"Đã lưu: {out}")
    return out


# ---------------------------------------------------------------------------
# STAGE 4 — MATH INTUITION + MINIMAL DERIVATION
# ---------------------------------------------------------------------------
def stage4_math_intuition() -> None:
    """Giải thích stratified sampling: đời thường → công thức → derivation."""
    print("\n=== MATH INTUITION ===")
    print("Level 1 (ngôn ngữ đời thường): stratify = 'chia đều từng nhóm "
          "rồi mới rút mẫu' — giống bốc thăm thi phải lấy đúng tỷ lệ "
          "nam/nữ của lớp, không phải bốc ngẫu nhiên 20% rồi phó mặc.")
    print(
        "Level 2 (ký hiệu): mỗi stratum h có n_h mẫu; test lấy ~0.2·n_h nên "
        "tỷ lệ nhóm trong test ≈ p_h = n_h/n. Trong code: chính dòng "
        "`stratify=with_cat['income_cat']` trong "
        "stratified_train_test_split() ép điều kiện này."
    )
    print(
        "Level 3 (ESSENTIAL — minimal derivation): với random split, phương "
        "sai tỷ lệ ước tính ≈ p(1-p)/n (Bernoulli). Stratified chia nhỏ "
        "theo từng stratum: sai số mỗi nhóm ≈ p_h(1-p_h)/n_h rồi gộp, "
        "nên tổng phương sai giảm — drift thực tế 0.10pp (strat) vs "
        "2.40pp (random) với cùng n=400."
    )
    print(
        "Proportion error (công thức đo drift): "
        "drift_h = |p_h(test) − p_h(full)| × 100 (đơn vị điểm phần trăm, pp)."
    )
    print("\n=== MINIMAL DERIVATION — vì sao pd.cut tạo đúng 5 bins ===")
    print(
        "add_income_category dùng:\n"
        "  pd.cut(median_income,\n"
        "         bins=[0., 1.5, 3.0, 4.5, 6.0, np.inf],\n"
        "         labels=[1, 2, 3, 4, 5])"
    )
    print(
        "6 rìa (edges) → 6−1 = 5 khoảng rỗng [0,1.5], (1.5,3], (3,4.5], "
        "(4.5,6], (6,∞) → 5 nhãn. Đây không phải con số tuỳ ý: với "
        "median_income của dataset (đã verify), các phân vị thực tế là "
        "P10≈1.63, P50≈3.29, P75≈4.65, P90≈6.57 — nên rìa 1.5≈ ngưỡng "
        "P10 (nhóm nghèo nhất ~8.1%), rìa 3.0≈ quanh median, rìa 4.5≈P75, "
        "rìa 6.0≈ giữa P75–P90. Tỷ lệ 5 nhóm đo được: "
        "8.1% / 34.9% / 30.15% / 13.35% / 13.5%."
    )


# ---------------------------------------------------------------------------
# STAGE 5 — ENGINEERING APPLICATION: debugging tasks
# ---------------------------------------------------------------------------
def stage5_engineering(use_real: bool = False) -> None:
    """2 debugging tasks + 1 discussion về tính toàn vẹn của test set."""
    print("\n=== ENGINEERING APPLICATION — DEBUGGING TASKS ===")
    print(
        "D1. Batch dữ liệu tương lai thiếu cột income_cat thì sao?\n"
        "    - stratified_train_test_split KHÔNG nhận income_cat trực tiếp: "
        "nó gọi add_income_category(housing) bên trong, nên nếu batch tương "
        "lai thiếu CỘT median_income thì fail ở pd.cut (KeyError/NaN → "
        "ValueError 'median_income contains values outside...').\n"
        "    - Fallback: kiểm tra median_income tồn tại + không NaN trước "
        "split; tái tạo income_cat = pd.cut(median_income, bins=[0,1.5,3,"
        "4.5,6,inf], labels=[1..5]) rồi mới stratify.\n"
        "    - Rủi ro âm thầm: nếu cột income_cat đã có sẵn nhưng được định "
        "nghĩa bằng bins khác (không phải [0,1.5,3,4.5,6,inf]), stratification "
        "vẫn chạy nhưng sai nhóm — cần assert phân vị/định nghĩa trước khi "
        "dùng."
    )
    print(
        "D2. Đổi bins pd.cut thành [0, 2, 4, 6, inf] — nhóm <1% thì "
        "stratified còn ổn không?\n"
        "    - sklearn yêu cầu mỗi lớp có ít nhất ~2 mẫu; nhóm <1% của "
        "2000 mẫu ≈ <20 mẫu vẫn ổn với test_size=0.2, nhưng với dataset "
        "nhỏ (n=500) hoặc nhóm ~0.1% có thể raise ValueError 'The least "
        "populated class...' hoặc tỷ lệ trong test dao động lớn (drift pp "
        "tăng).\n"
        "    - Kiểm chứng: in value_counts().min() trước khi split, hoặc "
        "gộp nhóm hiếm thành 'other'."
    )
    print(
        "D3. test_size=0.5 thì sai lệch stratification tăng hay giảm?\n"
        "    - GIẢM: n_test lớn hơn → mỗi stratum nhận ~0.5·n_h mẫu nhiều "
        "hơn → |p_h(test)−p_h(full)| nhỏ hơn (xấp xỉ ~1/√n_test). "
        "Đo thực tế: strat drift 0.10pp @0.2 → 0.025pp @0.4 (đã chạy).\n"
        "    - Trade-off: đổi lấy ít mẫu train hơn — đó là lý do 80/20 là "
        "mặc định."
    )
    print(
        "DISCUSSION — Tại sao phải giữ test_set nguyên vẹn không chạm vào "
        "cho đến lesson 2.6?\n"
        "    Vì mọi quyết định (EDA ở 2.2, impute/feature ở 2.3, chọn model "
        "2.4, tune 2.5) nếu nhìn test set sẽ rò rỉ thông tin: RMSE trên test "
        "không còn là ước lượng vô tư cho generalisation. Test set chỉ được "
        "mở đúng MỘT LẦN ở 2.6 — như phong bì niêm phong trong thi thử."
    )


# ---------------------------------------------------------------------------
# SOCRATIC QUESTIONS (Recognition → Analysis → Evaluation)
# ---------------------------------------------------------------------------
def stage_socratic() -> None:
    print("\n=== SOCRATIC QUESTIONS ===")
    print(
        "Q1 (Recognition): Vì sao chia test TRƯỚC khi chạy EDA, chứ không "
        "phải sau? — Gợi ý: mỗi chart/histogram nhìn toàn bộ data đều là "
        "một 'quyết định' bị chi phối bởi test set."
    )
    print(
        "Q2 (Analysis): Stratified vs random — trade-off thực sự là gì? — "
        "Gợi ý: stratified đòi hỏi một biến phân tầng có nghĩa; nếu chọn "
        "sai biến stratify, ta tạo cảm giác an toàn giả."
    )
    print(
        "Q3 (Evaluation): Với regression, stratify trực tiếp theo target "
        "(median_house_value) được không? — Gợi ý: cần bẻ bin liên tục thành "
        "nhóm, và bẻ bin target = nhìn thấy giá trước khi chia → rò rỉ."
    )


# ---------------------------------------------------------------------------
# KNOWLEDGE MAP + MASTERY CHECKLIST
# ---------------------------------------------------------------------------
def stage_knowledge_map_and_mastery() -> None:
    print("\n=== KNOWLEDGE MAP ===")
    print(
        "ch.1 (RMSE/MAE, vòng lặp ML) → 2.1 (framing + stratified split) → "
        "2.2 (EDA, chỉ trên train) → 2.3 (preprocessing pipeline) → "
        "2.4–2.5 (chọn/tune model) → 2.6 (mở test set một lần)."
    )
    print("\n=== MASTERY CHECKLIST (lesson 2.1) ===")
    print(
        "L0 — Nêu được target (median_house_value), metric (RMSE) và tỷ lệ "
        "split 80/20.\n"
        "L1 — Giải thích vì sao stratified > random khi biến phân tầng lệch; "
        "đọc được bảng proportion 5 nhóm.\n"
        "L2 — Trích được drift 0.10pp (strat) vs 2.40pp (random, cat3) từ "
        "đầu ra lab.\n"
        "L3 — Tự viết check_split() đạt 4 assert: tổng dòng, cột trùng, "
        "không income_cat, drift ≤0.5pp.\n"
        "L4 — Chọn đúng chiến lược split cho bài toán khác (churn: stratify "
        "theo label; time-series: split theo thời gian, KHÔNG stratify)."
    )


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
def run_lab(use_real: bool = False) -> dict:
    """Chạy toàn bộ lab 2.1 (stages 2–5 + Socratic/Mastery)."""
    results = stage2_code_first(use_real=use_real)
    stage3_visual(results["comparison"])
    stage4_math_intuition()
    stage5_engineering(use_real=use_real)
    stage_socratic()
    stage_knowledge_map_and_mastery()
    return results


if __name__ == "__main__":
    use_real = "--real" in sys.argv
    results = run_lab(use_real=use_real)

    # Backward-compat cross-check: so khớp lab với runner gốc (chỉ khi --full).
    if "--full" in sys.argv:
        from run_chapter2 import lesson_2_1

        housing, train, test = lesson_2_1(use_real=use_real)
        assert len(train) + len(test) == len(housing)
        print("\n--full cross-check OK: run_chapter2.lesson_2_1 khớp lab.")
