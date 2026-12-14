"""Generate solutions and visualizations for Lesson 9.6: Color Image Segmentation.

Run:
    python generate_solutions.py

Outputs:
    lesson_9_6_solutions.json
    outputs/lesson_9_6_metrics.csv
    outputs/01_original_image.png
    outputs/02_segmentation_comparison.png
    outputs/03_inertia_vs_k.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

try:
    from skimage.data import astronaut
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing scikit-image. Install with: pip install scikit-image"
    ) from exc

HERE = Path(__file__).resolve().parent
CLUSTER_COUNTS = (3, 8, 16)
RANDOM_STATE = 42
# Downsample factor for the JSON: store every STRIDE-th pixel in each axis
# so the JSON stays compact (128x128 = 16384 pixels per k).
STRIDE = 4


def main() -> None:
    # 1) Load the astronaut image (512x512x3 uint8 RGB).
    source = astronaut()
    height, width, channels = source.shape
    assert channels == 3

    print("=== DATASET ===")
    print(f"Image shape: ({height}, {width}, {channels})")
    print(f"Total pixels: {height * width:,}")
    print(f"Feature per pixel: RGB (3 dimensions)")

    # 2) Reshape to (n_pixels, 3) for KMeans.
    X = source.reshape(-1, 3).astype(np.float32)
    n_pixels = X.shape[0]
    print(f"X shape for KMeans: {X.shape}")

    # 3) Fit KMeans for each k.
    results = []
    segmented_arrays = {}
    for k in CLUSTER_COUNTS:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=3,
            max_iter=100,
            random_state=RANDOM_STATE,
        )
        model.fit(X)

        # Replace each pixel with its cluster centroid RGB.
        seg_flat = model.cluster_centers_[model.labels_]
        seg = np.clip(np.rint(seg_flat), 0, 255).astype(np.uint8)
        seg = seg.reshape(height, width, channels)

        unique_colors = int(np.unique(seg.reshape(-1, 3), axis=0).shape[0])

        results.append({
            "k": int(k),
            "inertia": round(float(model.inertia_), 2),
            "n_iter": int(model.n_iter_),
            "unique_colors": unique_colors,
            "centroids": [[int(c) for c in centroid] for centroid in model.cluster_centers_],
        })

        # Store downsampled segmented image for the JSON (every STRIDE-th pixel).
        ds = seg[::STRIDE, ::STRIDE, :]
        ds_h, ds_w, _ = ds.shape
        # Flatten to list of [r, g, b] triples.
        flat = ds.reshape(-1, 3).tolist()
        segmented_arrays[f"k{k}"] = {
            "height": ds_h,
            "width": ds_w,
            "stride": STRIDE,
            "pixels": flat,
        }

        print(f"\nk={k}: inertia={model.inertia_:.2f}, iters={model.n_iter_}, "
              f"unique_colors={unique_colors}")

    # 4) Also store the original image downsampled the same way.
    orig_ds = source[::STRIDE, ::STRIDE, :]
    orig_ds_h, orig_ds_w, _ = orig_ds.shape
    orig_flat = orig_ds.reshape(-1, 3).tolist()

    # 5) Assemble JSON payload.
    payload = {
        "meta": {
            "image_name": "astronaut",
            "original_shape": [height, width, channels],
            "n_pixels": n_pixels,
            "n_features": 3,
            "feature_description": "RGB pixel values (no spatial coordinates)",
            "random_state": RANDOM_STATE,
            "kmeans_init": "k-means++",
            "kmeans_n_init": 3,
            "kmeans_max_iter": 100,
            "downsample_stride": STRIDE,
            "downsampled_shape": [orig_ds_h, orig_ds_w],
        },
        "original_image": orig_flat,
        "cluster_counts": list(CLUSTER_COUNTS),
        "results": results,
        "segmented_arrays": segmented_arrays,
    }

    out_json = HERE / "lesson_9_6_solutions.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json} ({out_json.stat().st_size:,} bytes)")

    # 6) CSV.
    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "lesson_9_6_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("k,inertia,n_iter,unique_colors\n")
        for r in results:
            f.write(f"{r['k']},{r['inertia']},{r['n_iter']},{r['unique_colors']}\n")
    print(f"Saved: {csv_path}")

    # 7) Plot 1: Original image.
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(source)
    ax.set_title(f"Original astronaut image ({height}x{width} RGB)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "01_original_image.png", dpi=140)
    plt.close(fig)

    # 8) Plot 2: Segmentation comparison (2x2 grid: original + k=3,8,16).
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    axes[0].imshow(source)
    axes[0].set_title(f"Original\n{height}x{width} RGB")
    axes[0].axis("off")

    for ax, r in zip(axes[1:], results):
        k = r["k"]
        seg_data = segmented_arrays[f"k{k}"]
        # Reconstruct from flat list.
        pixels = np.array(seg_data["pixels"], dtype=np.uint8)
        seg_img = pixels.reshape(seg_data["height"], seg_data["width"], 3)
        ax.imshow(seg_img)
        ax.set_title(
            f"K-Means k={k}\n"
            f"{r['unique_colors']} colors | inertia={r['inertia']:.0f} | "
            f"{r['n_iter']} iters"
        )
        ax.axis("off")

    fig.suptitle("Color Image Segmentation with K-Means", fontsize=15)
    fig.tight_layout()
    fig.savefig(out_dir / "02_segmentation_comparison.png", dpi=140)
    plt.close(fig)

    # 9) Plot 3: Inertia vs k (elbow curve).
    fig, ax = plt.subplots(figsize=(8, 5))
    ks = [r["k"] for r in results]
    inertias = [r["inertia"] for r in results]
    ax.plot(ks, inertias, "o-", color="#1f77b4", linewidth=2, markersize=9)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (sum of squared distances to centroids)")
    ax.set_title("Inertia vs k — the elbow method")
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    for k_val, inertia in zip(ks, inertias):
        ax.annotate(
            f"{inertia:,.0f}",
            (k_val, inertia),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_dir / "03_inertia_vs_k.png", dpi=140)
    plt.close(fig)

    print(f"Saved 3 plots to {out_dir}")


if __name__ == "__main__":
    main()
