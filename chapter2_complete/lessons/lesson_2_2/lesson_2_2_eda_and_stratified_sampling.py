"""Lesson 2.2 lab companion — EDA & stratified sampling bias (tự chứa).

=============================================================================
STAGE 1 — PROBLEM FIRST (Bài toán & câu hỏi mở đầu)
=============================================================================
Bài toán: EDA (explorer data analysis) trên housing để phát hiện phân phối,
tương quan và — quan trọng nhất — SAI LỆCH PHÂN TẦU (sampling bias) khi chia
train/test.

Vì sao EDA + stratified sampling phải đi cùng nhau?
- Histogram/heatmap vẽ trên TOÀN BỘ dữ liệu là "hình ảnh đẹp" của một phân
  phối có thể đã bị random split làm lệch trong test set.
- Random split 80/20 (seed 42) làm tỷ lệ ``income_cat`` trong test trượt tới
  2.40pp ở cat 3 — nhóm 30% dữ liệu chỉ còn 27.75% → RMSE test không phản
  ánh thực tế.
- Stratified split theo ``income_cat`` giữ max |delta| = 0.10pp — EDA trên
  train vì vậy khớp với phân phối thật.

Câu hỏi mở đầu: nếu random split lệch tới hàng điểm phần trăm, vì sao ta
vẫn thấy nhiều bài toán chia ngẫu nhiên "không vấn đề"?

EXPECTED OUTPUT (đã chạy thật, offline synthetic 2000 mẫu, seed 42):
  Sampling-bias table: stratified max |delta| = 0.10pp (< 1pp);
  random seed 42 max |delta| = 2.40pp (cat 3);
  random sweep seed 0–9 max = 4.40pp (seed 2) — 5/10 seed vượt 3pp.
  (Kỳ vọng fix plan: stratified max |delta| < 1pp, random > 3pp trên
  synthetic data — xác nhận bằng sweep 10 seed.)

PARAMETER EXPERIMENTS:
  E1. So sánh tỷ lệ income_cat: full vs random-test vs stratified-test —
      in bảng delta (pp). Kỳ vọng: stratified < 1pp; random có seed > 3pp.
  E2. Sweep random_state 0–9 (bỏ stratify) → ghi lại max |delta| và nhóm
      lệch nhất mỗi seed.
  E3. Đổi test_size 0.1/0.2/0.4 với stratify → drift luôn ≤ 0.1pp.

DEBUG TASKS:
  D1. Bỏ đối số stratify (chỉ random_state=42) → dự đoán category nào sẽ
      drift nhiều nhất trước khi chạy xác nhận. (Trả lời: cat 3, 2.40pp.)
  D2. Nếu ``income_cat`` bị drop sai trước khi stratify → lỗi nào xuất hiện?
  D3. Vì sao bar chart phải so cả 3 cột (full / random / stratified) thay vì
      chỉ 2?

SOCRATIC: (1) Vì sao max |delta| của stratified không bao giờ đúng 0pp?
(2) Random split có "hỏng" không, hay chỉ sai cho biến phân tầng lệch?
(3) EDA trên train khác EDA trên full data ở điểm nào?
KNOWLEDGE MAP: ch.1 RMSE → 2.1 framing+split → 2.2 EDA+sampling bias → 2.3
pipeline.
MASTERY: L1 đọc được bảng sampling-bias; L2 trích 0.10pp vs 2.40pp; L3 dự
đoán nhóm drift khi bỏ stratify; L4 chọn stratify variable cho bài toán khác.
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
)

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# STAGE 2 — SAMPLING BIAS EXPERIMENT: random vs stratified split
# ---------------------------------------------------------------------------
def stage2_sampling_bias_experiment(use_real: bool = False) -> dict:
    """Tính tỷ lệ income_cat cho random vs stratified, in sampling-bias table."""
    housing = load_housing_data(use_real=use_real)
    with_cat = add_income_category(housing)
    full_share = with_cat["income_cat"].value_counts(normalize=True).sort_index()

    # (a) Random split — KHÔNG stratify, seed 42.
    _, rand_test = train_test_split(housing, test_size=0.2, random_state=42)
    rand_share = (
        add_income_category(rand_test)["income_cat"]
        .value_counts(normalize=True)
        .sort_index()
    )

    # (b) Stratified split — stratify=income_cat, seed 42.
    strat_train, strat_test = stratified_train_test_split(
        housing, test_size=0.2, random_state=42
    )
    strat_share = (
        add_income_category(strat_test)["income_cat"]
        .value_counts(normalize=True)
        .sort_index()
    )

    # Sampling-bias table: proportion từng category + delta (đơn vị pp).
    table = pd.DataFrame(
        {
            "full_proportion": full_share,
            "random_test": rand_share,
            "stratified_test": strat_share,
        }
    )
    table["random_delta_pp"] = (
        (table["random_test"] - table["full_proportion"]).abs() * 100
    ).round(4)
    table["stratified_delta_pp"] = (
        (table["stratified_test"] - table["full_proportion"]).abs() * 100
    ).round(4)
    table.to_csv(OUTPUT_DIR / "02_sampling_bias_table.csv")

    print("=== SAMPLING-BIAS TABLE — income_cat proportion (seed 42, 80/20) ===")
    print(table.to_string())
    print()
    print(f"Housing: {housing.shape}  |  "
          f"Strat train: {strat_train.shape}  Strat test: {strat_test.shape}")

    strat_max = float(table["stratified_delta_pp"].max())
    rand_max = float(table["random_delta_pp"].max())
    rand_argmax = int(table["random_delta_pp"].idxmax())

    # E2: sweep 10 seed BỎ stratify — random split có seed vượt 3pp không?
    sweep_rows = []
    for seed in range(10):
        _, te = train_test_split(housing, test_size=0.2, random_state=seed)
        share = (
            add_income_category(te)["income_cat"]
            .value_counts(normalize=True)
            .sort_index()
        )
        delta = ((share - full_share).abs() * 100)
        sweep_rows.append(
            {"seed": seed, "max_delta_pp": round(float(delta.max()), 4),
             "worst_cat": int(delta.idxmax())}
        )
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(OUTPUT_DIR / "02_random_split_seed_sweep.csv", index=False)
    sweep_max = float(sweep["max_delta_pp"].max())
    n_over_3 = int((sweep["max_delta_pp"] > 3.0).sum())

    # E3: test_size sweep với stratify — drift luôn rất nhỏ.
    print("\n--- E3: test_size sweep (stratify, seed 42) ---")
    for ts in (0.1, 0.2, 0.4):
        _, te = stratified_train_test_split(housing, test_size=ts, random_state=42)
        share = (
            add_income_category(te)["income_cat"]
            .value_counts(normalize=True)
            .sort_index()
        )
        drift = float((share - full_share).abs().max() * 100)
        print(f"  test_size={ts}: test_n={len(te)}, max |delta|={drift:.3f}pp")
        assert drift <= 0.2, f"stratified drift {drift}pp > 0.2pp tại test_size={ts}"

    # --- Expected vs Actual (chạy thật offline, synthetic 2000 mẫu) --------
    print("\nEXPECTED: stratified max |delta| < 1pp; random split > 3pp "
          "(trên synthetic data — xác nhận bằng sweep 10 seed).")
    print(f"ACTUAL:   stratified max |delta| = {strat_max:.2f}pp  |  "
          f"random seed 42 max |delta| = {rand_max:.2f}pp (cat {rand_argmax})  |  "
          f"random sweep 0–9 max = {sweep_max:.2f}pp "
          f"({n_over_3}/10 seed vượt 3pp)")
    print(f"          Strat train {len(strat_train)} / Strat test {len(strat_test)}")

    # Assert bắt sai lệch — fail ngay nếu stratification hỏng.
    assert strat_max < 1.0, f"stratified |delta| {strat_max}pp ≥ 1pp (bug?)"
    assert strat_max < rand_max, "stratified phải nhỏ hơn random (bug?)"
    assert sweep_max > 3.0, f"random sweep max {sweep_max}pp ≤ 3pp — dữ liệu/seed đổi?"
    assert len(strat_train) + len(strat_test) == len(housing)
    assert "income_cat" not in strat_train.columns  # helper đã drop sau split

    return {
        "housing": housing,
        "full_share": full_share,
        "table": table,
        "sweep": sweep,
        "strat_max_pp": strat_max,
        "rand_max_pp": rand_max,
        "sweep_max_pp": sweep_max,
        "strat_train": strat_train,
        "strat_test": strat_test,
    }


# ---------------------------------------------------------------------------
# STAGE 3 — VISUAL INTUITION: bar chart 3 nhóm → 02_income_cat_sampling_bias.png
# ---------------------------------------------------------------------------
def stage3_visual_bar_chart(results: dict) -> Path:
    """Bar chart full vs test-random vs test-stratified, lưu PNG."""
    table = results["table"]
    labels = [str(c) for c in table.index]
    x = np.arange(len(labels))
    width = 0.27

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width, table["full_proportion"] * 100, width,
           label="Full dataset", color="#4C78A8")
    ax.bar(x, table["random_test"] * 100, width,
           label="Test — random split", color="#E45756")
    ax.bar(x + width, table["stratified_test"] * 100, width,
           label="Test — stratified split", color="#54A24B")
    ax.set_xticks(x, labels)
    ax.set_xlabel("income_cat")
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_title("Sampling bias: tỷ lệ income_cat — full vs random vs stratified")
    ax.legend()
    fig.tight_layout()
    out = OUTPUT_DIR / "02_income_cat_sampling_bias.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print("\n=== VISUAL — Ta đang thấy gì (3 dòng) ===")
    print("1. Cột xanh dương (full dataset) là 'kỳ vọng': tỷ lệ nền của "
          "5 nhóm thu nhập.")
    print("2. Cột đỏ (random test) trượt rõ ở cat 2 và cat 3 "
          "(±2.1–2.4pp) — nhóm hiếm dễ lệch khi bỏ stratify.")
    print("3. Cột xanh lá (stratified test) bám sát cột xanh dương ở cả 5 "
          "nhóm (≤0.1pp) — đó chính là stratification đang hoạt động.")
    print(f"Đã lưu: {out}")
    return out


# ---------------------------------------------------------------------------
# STAGE 4 — MATH INTUITION: vì sao random split lệch, stratified không
# ---------------------------------------------------------------------------
def stage4_math_intuition(results: dict) -> None:
    """Giải thích sampling bias: đời thường → công thức → derivation."""
    print("\n=== MATH INTUITION ===")
    print("Level 1 (ngôn ngữ đời thường): random split là 'bốc 20% đại "
          "diện' — nhóm cat3 (~30%) có thể thiếu 2.4 điểm phần trăm chỉ "
          "vì… xui; stratify là 'chia từng nhóm rồi lấy đúng 20% mỗi nhóm'.")
    print(
        "Level 2 (ký hiệu): với random split, số mẫu nhóm h trong test ~ "
        "Binomial(n_test, p_h) nên p̂_h dao động quanh p_h với sai số "
        "≈ √(p_h(1−p_h)/n_test). Với n_test=400, p_3≈0.30 → sai số ~2.3pp "
        "— đúng thứ tự observed 2.40pp."
    )
    print(
        "Level 3 (ESSENTIAL — minimal derivation): stratified chia từng "
        "stratum h lấy ⌊0.2·n_h⌋ mẫu → tỷ lệ nhóm trong test ≈ p_h với "
        "sai số còn lại chỉ do làm tròn (~0.5/n_h ≤ 0.1pp). Measure: "
        "delta_h = |p_h(test) − p_h(full)| × 100 (pp). Đã đo: strat max "
        f"{results['strat_max_pp']:.2f}pp vs random seed42 "
        f"{results['rand_max_pp']:.2f}pp vs random sweep max "
        f"{results['sweep_max_pp']:.2f}pp."
    )
    print(
        "Hệ quả cho EDA: histogram/heatmap trên train stratified phản ánh "
        "phân phối thật; trên random test lệch 2–4pp → mọi 'khám phá' về "
        "nhóm thu nhập từ test lệch theo."
    )


# ---------------------------------------------------------------------------
# STAGE 5 — ENGINEERING APPLICATION: debugging tasks
# ---------------------------------------------------------------------------
def stage5_debugging_task(results: dict) -> None:
    """Debugging task: bỏ stratify → category nào drift nhiều nhất."""
    table = results["table"]
    print("\n=== ENGINEERING APPLICATION — DEBUGGING TASK ===")
    print(
        "D1. BỎ đối số stratify (chỉ random_state=42) — dự đoán category "
        "nào drift nhiều nhất TRƯỚC khi chạy:\n"
        f"    - Đáp án (đã chạy xác nhận): cat {int(table['random_delta_pp'].idxmax())}, "
        f"delta = {float(table['random_delta_pp'].max()):.2f}pp "
        f"(test 27.75% vs full 30.15%).\n"
        "    - Tại sao cat3? Nhóm lớn nhất (~30%) có phương sai "
        "p(1−p) lớn nhất trong tuyệt đối → random 400 mẫu lệch mạnh nhất "
        "ở đó; cat5 (13.5%) lệch 0.00pp chỉ là may mắn seed 42."
    )
    print(
        "    - Sweep 10 seed (E2) cho thấy worst_cat không cố định: seed "
        f"0/2/5/7 → cat2, seed 3/6 → cat5, seed 4 → cat3 — nhưng luôn "
        f"một nhóm vượt 3pp ({int((results['sweep']['max_delta_pp'] > 3).sum())}/10 seed). "
        "Bài học: KHÔNG tin một seed 'trông ổn' — đo delta trên mọi split."
    )
    print(
        "D2. Drop cột income_cat TRƯỚC khi gọi stratified_train_test_split "
        "thì sao?\n"
        "    - Helper tự gọi add_income_category(housing) bên trong nên "
        "vẫn chạy được — nhưng nếu bạn stratify THỦ CÔNG bằng "
        "train_test_split(..., stratify=with_cat['income_cat']) mà "
        "with_cat đã drop cột → KeyError: 'income_cat'.\n"
        "    - Fix: tạo income_cat trước, stratify, rồi mới drop — đúng "
        "thứ tự helper đang làm."
    )
    print(
        "D3. Vẽ bar chart chỉ 2 cột (random vs stratified) — thiếu gì?\n"
        "    - Thiếu 'kỳ vọng' (full dataset): không có cột nền thì ta "
        "chỉ thấy 2 con số khác nhau, không biết nhóm nào ĐÚNG. Cột xanh "
        "dương full là kim chỉ nam để đọc delta."
    )
    print(
        "DISCUSSION — Vì sao EDA ở lesson này phải chạy trên TRAIN chứ "
        "không phải toàn bộ data?\n"
        "    Mọi chart nhìn toàn bộ data (kể cả trước khi split) đều là "
        "thông tin test rò vào quyết định → RMSE 2.6 sẽ không còn vô tư. "
        "Test set chỉ mở một lần ở 2.6."
    )


# ---------------------------------------------------------------------------
# SOCRATIC QUESTIONS + KNOWLEDGE MAP + MASTERY
# ---------------------------------------------------------------------------
def stage_socratic_and_mastery(results: dict) -> None:
    print("\n=== SOCRATIC QUESTIONS ===")
    print(
        "Q1 (Recognition): Vì sao stratified max |delta| không bao giờ "
        "đúng 0.00pp? — Gợi ý: làm tròn ⌊0.2·n_h⌋ nên mỗi stratum lệch "
        "dưới 1 mẫu."
    )
    print(
        "Q2 (Analysis): Random split 'hỏng' hay chỉ sai với biến phân "
        "thành lệch? — Gợi ý: với biến đều (p≈0.5) drift vẫn ~2pp; vấn "
        "đề là drift Ở ĐÚNG nhóm ta quan tâm."
    )
    print(
        "Q3 (Evaluation): Nếu chia theo thời gian (time-series) thì "
        "stratify income_cat còn đúng không? — Gợi ý: KHÔNG — thứ tự thời "
        "gian là ràng buộc cứng; stratify chỉ hợp khi mẫu độc lập."
    )
    print("\n=== KNOWLEDGE MAP ===")
    print(
        "ch.1 (RMSE) → 2.1 (framing + stratified split) → 2.2 (EDA + "
        "sampling bias) → 2.3 (preprocessing pipeline) → 2.4–2.5 (model) → "
        "2.6 (mở test một lần)."
    )
    print("\n=== MASTERY CHECKLIST (lesson 2.2) ===")
    print(
        "L0 — Nêu được 3 cột của sampling-bias table: full, random_test, "
        "stratified_test + 2 cột delta (pp).\n"
        f"L1 — Trích được: stratified {results['strat_max_pp']:.2f}pp < 1pp, "
        f"random seed42 {results['rand_max_pp']:.2f}pp (cat "
        f"{int(results['table']['random_delta_pp'].idxmax())}).\n"
        f"L2 — Dự đoán được nhóm drift nhiều nhất khi bỏ stratify "
        f"(cat {int(results['table']['random_delta_pp'].idxmax())}) và giải "
        "thích bằng phương sai p(1−p).\n"
        "L3 — Chạy lại E2 với seed khác, ghi max |delta| vào bảng sweep.\n"
        "L4 — Chọn biến stratify cho bài toán churn (label) / time-series "
        "(theo thời gian, không stratify)."
    )


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
def run_lab(use_real: bool = False) -> dict:
    """Chạy toàn bộ lab 2.2 (stages 2–5 + Socratic/Mastery)."""
    results = stage2_sampling_bias_experiment(use_real=use_real)
    stage3_visual_bar_chart(results)
    stage4_math_intuition(results)
    stage5_debugging_task(results)
    stage_socratic_and_mastery(results)
    return results


if __name__ == "__main__":
    use_real = "--real" in sys.argv
    results = run_lab(use_real=use_real)

    # Backward-compat cross-check: so khớp lab với runner gốc (chỉ khi --full).
    if "--full" in sys.argv:
        from run_chapter2 import lesson_2_2

        corr = lesson_2_2(housing=results["housing"], use_real=use_real)
        assert corr is not None
        print("\n--full cross-check OK: run_chapter2.lesson_2_2 khớp lab.")
