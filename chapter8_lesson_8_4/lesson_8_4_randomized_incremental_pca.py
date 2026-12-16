"""Lesson 8.4 — Randomized PCA & Incremental PCA.

A runnable, bilingual companion to Chapter 8 of Hands-On Machine Learning,
3rd Edition. The experiments compare full SVD PCA, randomized PCA, and
IncrementalPCA on a deterministic synthetic dataset, then demonstrate memmap.

## Problem First
Vì sao cần Randomized/Incremental PCA? Full SVD trên ma trận 1500×1000 (đo trong
script: Full PCA ~10.5s) tốn thời gian O(min(mn²)) và RAM O(mn); với MNIST 60000×784
dữ liệu không thể chứa vừa bộ nhớ. Câu hỏi: làm sao giữ được PCA mà không cần nạp
toàn bộ X vào RAM? Hai cách mới: (1) randomized — nén X bằng phép chiếu ngẫu nhiên
(sketch) rồi SVD ma trận nhỏ hơn; (2) incremental — ăn dữ liệu theo mini-batch vừa
khớp RAM (hoặc đọc từ đĩa qua memmap). Điều cả hai KHÔNG giải quyết: cả hai đều là
xấp xỉ — đổi độ chính xác lấy thời gian/bộ nhớ.

## Math intuition
Level 1 — randomized: thay vì nhân toàn bộ X, ta chiếu X xuống ma trận Gaussian
Ω ∈ R^(n×r), SVD XΩ ≈ UΣVᵀ rồi khôi phục V — SVD trên ma trận nhỏ hơn, kết quả gần
đúng (sketching). Incremental: fit lần lượt trên batch 300 dòng, mỗi partial_fit cập
nhật thống kê trung bình/phương sai tích lũy (kiểu Welford) — cùng tham số như fit
toàn bộ nhưng không bao giờ nạp hết X vào RAM.
Level 2 (ký hiệu ↔ code): PCA(svd_solver='randomized', n_components=k,
random_state=…) ↔ lệnh fit PCA trong run_main; IncrementalPCA.partial_fit(batch) ↔
vòng lặp trong fit_incremental_partial.

## Minimal derivation
- WHY: không đủ RAM/thời gian cho full SVD trên dữ liệu lớn (n hoặc d lớn).
- HOW: randomized = sketch (chiếu ngẫu nhiên rồi SVD nhỏ hơn); incremental = blockwise
  update (cập nhật thống kê theo từng batch, không giữ X trong RAM).
- TRADE-OFFS: randomized nhanh ~9× full với sai số rất nhỏ (angle ~1e-13°); incremental
  phụ thuộc batch_size, sai số lớn hơn (~1e-5°) nhưng tiết kiệm RAM tối đa.
- VERIFICATION: so subspace angle với full PCA — code dùng scipy.linalg.subspace_angles.
- CONNECTION: bài 8.2 (SVD) → bài này (8.4: randomized + incremental + memmap) →
  demo MNIST 784→154 (tùy chọn --mnist).

## Expected output (golden values — seed=42)
Nguồn: lesson_8_4_solutions.json (giá trị từ lần chạy thật trên máy mẫu):
- Full PCA — cumulative explained variance 0.999295, reconstruction MSE 0.021365, fit ~10.5s
- Randomized PCA — 0.999295 / 0.021365 (gần trùng full; max subspace angle ≈ 1.2e-13°), fit ~1.1s
- Incremental PCA — 0.999295 / 0.021365 (max angle ≈ 1.16e-05° — nhỏ nhưng CHƯA phải ~1e-13,
  đây chính là 'kết quả khác nhau chút' phải nhìn ra), fit ~6.0s
- memmap demo: reduced shape (1500, 30)
Ghi chú bắt buộc: fit_seconds là MACHINE-SPECIFIC — chỉ so thứ tự 'randomized nhanh
nhất', không so số tuyệt đối. Variance/MSE phải khớp ±1e-6; lệch hơn = bug.

## Debugging tasks
(1) Đặt BATCH_SIZE=20 (< n_components=30) rồi chạy: mong đợi ValueError
    'Every partial_fit batch must contain at least n_components samples' — guard trong
    fit_incremental_partial (vừa gắn với comment đã sửa ở dòng guard).
(2) Đổi N_LATENT từ 30 xuống 10 trong make_dataset: dự đoán variance tích lũy giảm so
    với golden 0.999295 — ít latent hơn nên giữ ít variance hơn; chạy rồi đối chiếu.
(3) Đổi N_COMPONENTS 30→10: dự đoán trước variance tích lũy giảm và MSE tăng — chạy
    rồi đối chiếu.
(4) Đổi random_state của randomized solver: subspace angle với full vẫn ~1e-13 — suy
    nghĩ: vì sao sign component vẫn có thể đảo mà angle không đổi?

## Socratic questions
1. (Recognition) Vì sao randomized PCA vẫn gọi là PCA?
2. (Understanding) batch_size ảnh hưởng gì đến kết quả IncrementalPCA?
3. (Application) Dữ liệu 50GB không vừa RAM — bạn chọn cách nào và vì sao?
4. (Analysis) Thấy max subspace angle full-vs-incremental = 1e-5 còn full-vs-randomized
   = 1e-13 — giải thích cơ chế nào tạo ra sự chênh lệch này?
5. (Evaluation) Khi nào KHÔNG nên dùng incremental (gợi ý: batch quá nhỏ so với
   n_components)?
6. (Creation) Thiết kế pipeline streaming: dữ liệu đến từng partition — mô tả
   fit/transform/memmap bằng lời.

## Knowledge map
Linear Algebra/SVD (bài 8.2) → BÀI NÀY (8.4: randomized + incremental + memmap) →
MNIST demo (784→154, sách) → bài 8.5+ (manifold). Variance ratio và reconstruction
MSE dùng lại đúng như bài 8.2.

## Mastery checklist (L1–L4)
- L1: giải thích được 2 thuật ngữ randomized/incremental.
- L2: chỉ ra được 3 dòng code tương ứng trong file này.
- L3: tự chạy script khớp golden values và sửa được bài debug batch_size.
- L4: chọn solver + batch_size cho dataset 50GB, nêu trade-off RAM/thời gian/độ chính xác.
Tiêu chí chuyển bài: đạt L3.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, IncrementalPCA

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 1_500
N_FEATURES = 1_000
N_LATENT = 30
N_COMPONENTS = 30
BATCH_SIZE = 300  # Debug (task 1): set to 20 (< N_COMPONENTS=30) to trip the short-tail guard.


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Create 1000-feature data driven by 30 latent variables plus small noise."""
    rng = np.random.default_rng(RANDOM_STATE)
    latent = rng.normal(size=(N_SAMPLES, N_LATENT))
    loadings = rng.normal(size=(N_LATENT, N_FEATURES))
    X = latent @ loadings + 0.15 * rng.normal(size=(N_SAMPLES, N_FEATURES))
    X = X.astype(np.float64)
    return X, latent


def fit_timed(model: Any, X: np.ndarray) -> tuple[Any, float]:
    start = time.perf_counter()
    model.fit(X)
    return model, time.perf_counter() - start


def mse_reconstruction(model: Any, X: np.ndarray) -> float:
    X_reduced = model.transform(X)
    X_recovered = model.inverse_transform(X_reduced)
    return float(np.mean((X - X_recovered) ** 2))


def fit_incremental_partial(X: np.ndarray, n_components: int, batch_size: int) -> tuple[IncrementalPCA, float]:
    """Fit IPCA by feeding mini-batches through partial_fit()."""
    model = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    start = time.perf_counter()
    for start_idx in range(0, len(X), batch_size):
        batch = X[start_idx:start_idx + batch_size]
        if len(batch) < n_components:
            # Guard: partial_fit needs >= n_components samples per batch, so reject a
            # too-small tail instead of merging it (fail fast with a clear error).
            raise ValueError("Every partial_fit batch must contain at least n_components samples.")
        model.partial_fit(batch)
    return model, time.perf_counter() - start


def fit_incremental_memmap(X: np.ndarray, n_components: int, batch_size: int) -> tuple[IncrementalPCA, Path, Path, float]:
    """Write raw float32 values to memmap, then stream batches into IPCA."""
    raw_path = OUT / "synthetic_features.mmap"
    reduced_path = OUT / "synthetic_reduced.mmap"
    mm = np.memmap(raw_path, dtype="float32", mode="w+", shape=X.shape)
    mm[:] = X.astype("float32")
    mm.flush()
    del mm

    X_mm = np.memmap(raw_path, dtype="float32", mode="r", shape=X.shape)
    model = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    start = time.perf_counter()
    for start_idx in range(0, len(X_mm), batch_size):
        model.partial_fit(X_mm[start_idx:start_idx + batch_size])
    elapsed = time.perf_counter() - start

    # Transform in batches too, so the reduced output need not be materialized all at once.
    reduced_shape = (X.shape[0], n_components)
    Z_mm = np.memmap(reduced_path, dtype="float32", mode="w+", shape=reduced_shape)
    for start_idx in range(0, len(X_mm), batch_size):
        Z_mm[start_idx:start_idx + batch_size] = model.transform(X_mm[start_idx:start_idx + batch_size])
    Z_mm.flush()
    del Z_mm, X_mm
    return model, raw_path, reduced_path, elapsed


def save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(models: dict[str, Any], X: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for name, model in models.items():
        cumulative = np.cumsum(model.explained_variance_ratio_)
        ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker="o", ms=3, label=name)
    ax.axhline(0.95, color="black", linestyle="--", linewidth=1, label="95% variance target")
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance ratio",
           title="Full PCA vs Randomized PCA vs Incremental PCA")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_explained_variance_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction(X: np.ndarray, models: dict[str, Any]) -> None:
    names, values = [], []
    for name, model in models.items():
        names.append(name)
        values.append(mse_reconstruction(model, X))
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bars = ax.bar(names, values)
    ax.set(ylabel="Reconstruction MSE", title=f"Reconstruction error with {N_COMPONENTS} components")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "02_reconstruction_mse.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_timing(rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    labels = [r["method"] for r in rows]
    times = [r["fit_seconds"] for r in rows]
    bars = ax.bar(labels, times)
    ax.set(ylabel="Fit time (seconds)", title="Observed fit time on this machine")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.4f}s", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "03_fit_time_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def run_main() -> dict[str, Any]:
    X, latent = make_dataset()
    print("Lesson 8.4 — Randomized PCA & Incremental PCA")
    print(f"Dataset: {X.shape[0]} samples × {X.shape[1]} features; latent factors={N_LATENT}")
    print(f"Target components={N_COMPONENTS}; incremental batch size={BATCH_SIZE}")

    # Math intuition (Level 1–2) — so sánh 3 cách fit trên cùng X:
    #   Randomized — chiếu X xuống ma trận Gaussian Ω rồi SVD XΩ ≈ UΣVᵀ, khôi phục V;
    #     ước lượng top-k subspace thay vì toàn bộ SVD (sketching), nhanh ~9× full.
    #   Incremental — cập nhật thống kê trung bình/phương sai tích lũy từng batch rồi SVD
    #     trên batch; không bao giờ nạp hết X vào RAM (và đọc được từ memmap).
    #   Sign của vector chính tùy ý (±1) nên phải so SUBSPACE (subspace angle), không so
    #     từng hệ số — chi tiết ở block 'Minimal derivation' bên dưới.
    full, full_time = fit_timed(PCA(n_components=N_COMPONENTS, svd_solver="full"), X)
    randomized, random_time = fit_timed(
        PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=RANDOM_STATE), X
    )
    incremental, incremental_time = fit_incremental_partial(X, N_COMPONENTS, BATCH_SIZE)

    models = {"Full PCA": full, "Randomized PCA": randomized, "Incremental PCA": incremental}
    timings = {"Full PCA": full_time, "Randomized PCA": random_time, "Incremental PCA": incremental_time}

    rows = []
    for name, model in models.items():
        rows.append({
            "method": name,
            "n_components": int(model.n_components_),
            "cumulative_explained_variance": float(np.sum(model.explained_variance_ratio_)),
            "reconstruction_mse": mse_reconstruction(model, X),
            "fit_seconds": timings[name],
        })
        print(f"{name:18s} | variance={rows[-1]['cumulative_explained_variance']:.6f} | "
              f"reconstruction MSE={rows[-1]['reconstruction_mse']:.6f} | time={timings[name]:.4f}s")

    # Expected output (reference, seed=42 — nguồn: lesson_8_4_solutions.json, đã chạy thật):
    #   Full PCA        | variance=0.999295 | reconstruction MSE=0.021365
    #   Randomized PCA  | variance=0.999295 | reconstruction MSE=0.021365
    #   Incremental PCA | variance=0.999295 | reconstruction MSE=0.021365
    #   Largest principal angle: full vs randomized ~1.2e-13 deg, full vs incremental ~1.2e-05 deg
    #   fit_seconds is MACHINE-SPECIFIC (reference: Full ~10.5s, Randomized ~1.1s,
    #   Incremental ~6.0s) — only compare the ORDER (randomized fastest), not absolutes.
    #   Variance/MSE must match within ±1e-6; a larger gap means a bug.

    # Minimal derivation (đo bằng code, không phải lý thuyết suông):
    #   MSE tái tạo = tổng phương sai bị bỏ qua = Σ_{i>k} λ_i — vì vậy mse_reconstruction()
    #     là 'ground truth' để so sánh 3 solver trên cùng X (cùng k = N_COMPONENTS).
    #   Subspace angle (principal angle) giữa 2 không gian con = góc lệch tối đa giữa các
    #     vector đơn vị tương ứng; vì sign của PC tùy ý nên phải so subspace chứ không so
    #     từng hệ số → np.degrees(subspace_angles(...)) bên dưới.
    from scipy.linalg import subspace_angles
    angle_random = np.degrees(subspace_angles(full.components_.T, randomized.components_.T))
    angle_incremental = np.degrees(subspace_angles(full.components_.T, incremental.components_.T))
    print("Largest principal angle (full vs randomized):", f"{np.max(angle_random):.6f} degrees")
    print("Largest principal angle (full vs incremental):", f"{np.max(angle_incremental):.6f} degrees")

    save_csv(rows, OUT / "pca_solver_comparison.csv")
    plot_comparison(models, X)
    plot_reconstruction(X, models)
    plot_timing(rows)

    mm_model, raw_path, reduced_path, memmap_time = fit_incremental_memmap(X, N_COMPONENTS, BATCH_SIZE)
    X_small = np.memmap(raw_path, dtype="float32", mode="r", shape=X.shape)
    Z_small = np.memmap(reduced_path, dtype="float32", mode="r", shape=(X.shape[0], N_COMPONENTS))
    print(f"Memmap input: {raw_path.name} | shape={X_small.shape} | dtype={X_small.dtype}")
    print(f"Memmap reduced: {reduced_path.name} | shape={Z_small.shape} | IPCA fit time={memmap_time:.4f}s")
    del X_small, Z_small

    # Precompute a compact interactive curve (1..20 components) for this deterministic dataset.
    curves: dict[str, list[dict[str, float | int]]] = {"Full PCA": [], "Randomized PCA": [], "Incremental PCA": []}
    interactive_k = [5, 10, 15, 20, 25, 30]
    for k in interactive_k:
        full_k = PCA(n_components=k, svd_solver="full").fit(X)
        rand_k = PCA(n_components=k, svd_solver="randomized", random_state=RANDOM_STATE).fit(X)
        inc_k = IncrementalPCA(n_components=k, batch_size=BATCH_SIZE)
        for start_idx in range(0, len(X), BATCH_SIZE):
            inc_k.partial_fit(X[start_idx:start_idx + BATCH_SIZE])
        for name, model in [("Full PCA", full_k), ("Randomized PCA", rand_k), ("Incremental PCA", inc_k)]:
            curves[name].append({
                "k": k,
                "variance": float(np.sum(model.explained_variance_ratio_)),
                "mse": mse_reconstruction(model, X),
            })

    payload = {
        "dataset": {"n_samples": X.shape[0], "n_features": X.shape[1], "n_latent": N_LATENT},
        "n_components": N_COMPONENTS,
        "batch_size": BATCH_SIZE,
        "summary": rows,
        "subspace_angles_degrees": {
            "randomized": angle_random.tolist(),
            "incremental": angle_incremental.tolist(),
        },
        "curves": curves,
        "notes": {
            "html_precomputed": True,
            "timings_machine_specific": True,
            "randomized_is_approximation": True,
            "ipca_uses_partial_fit": True,
        },
    }
    (HERE / "lesson_8_4_solutions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved CSV, JSON, figures, and memmap demonstration outputs in:", OUT)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist", action="store_true", help="Optionally run the book-aligned MNIST 784→154 demo (downloads OpenML data).")
    args = parser.parse_args()
    run_main()
    if args.mnist:
        run_mnist_demo()


def run_mnist_demo() -> None:
    from sklearn.datasets import fetch_openml
    print("\nFetching MNIST from OpenML (requires Internet)...")
    mnist = fetch_openml("mnist_784", as_frame=False)
    X_train = mnist.data[:60_000].astype(np.float32)
    print("MNIST training shape:", X_train.shape)
    print("Book example: PCA(n_components=154, svd_solver='randomized')")
    model = PCA(n_components=154, svd_solver="randomized", random_state=RANDOM_STATE)
    start = time.perf_counter()
    X_reduced = model.fit_transform(X_train)
    elapsed = time.perf_counter() - start
    print("Reduced shape:", X_reduced.shape)
    print("Explained variance:", float(model.explained_variance_ratio_.sum()))
    print("Fit + transform seconds:", f"{elapsed:.2f}")
    # Save only a small reconstruction sample to avoid creating a large extra file.
    X_recovered = model.inverse_transform(X_reduced[:12])
    fig, axes = plt.subplots(2, 12, figsize=(14, 2.8))
    for i in range(12):
        axes[0, i].imshow(X_train[i].reshape(28, 28), cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(X_recovered[i].reshape(28, 28), cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Recovered", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "04_mnist_reconstruction_optional.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
