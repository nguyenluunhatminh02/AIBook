"""Chapter 9, Lesson 6: color image segmentation with K-Means.

This lab follows the book's pixel-clustering workflow:
1. Load an RGB image.
2. Reshape (height, width, 3) into (n_pixels, 3).
3. Fit K-Means using RGB values only.
4. Replace each pixel with its assigned cluster centroid.
5. Reshape the segmented pixels back to the original image dimensions.

The book demonstrates this with ladybug.png and k=8. This runnable lab uses
scikit-image's built-in astronaut photo as a freely available practice image.
It performs COLOR segmentation only; it does not understand object identity.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

try:
    from skimage.data import astronaut
except ImportError as exc:  # pragma: no cover - dependency guidance
    raise SystemExit(
        "Missing scikit-image. Install dependencies with:\n"
        "python -m pip install scikit-image pillow numpy matplotlib scikit-learn"
    ) from exc


OUTPUT_DIR = Path(__file__).resolve().parent
INPUT_PATH = OUTPUT_DIR / "lesson_9_6_input_astronaut.png"
PLOT_PATH = OUTPUT_DIR / "lesson_9_6_image_segmentation.png"
CLUSTER_COUNTS = (3, 8, 16)
RANDOM_STATE = 42


def main() -> None:
    # Use an included sample image so the lab does not require a web download.
    source_image = astronaut()  # uint8 RGB array, shape (512, 512, 3)
    Image.fromarray(source_image).save(INPUT_PATH)

    # Pillow loads the image; convert to RGB to guarantee exactly 3 channels.
    image = np.asarray(Image.open(INPUT_PATH).convert("RGB"))
    height, width, channels = image.shape
    if channels != 3:
        raise ValueError(f"Expected 3 RGB channels, got {channels}.")

    # Each pixel becomes one 3D sample: [red, green, blue].
    X = image.reshape(-1, 3).astype(np.float32)

    print("=== Input image ===")
    print(f"Image shape (height, width, channels): {image.shape}")
    print(f"Number of pixels: {X.shape[0]:,}")
    print(f"Feature vector per pixel: RGB = {X.shape[1]} features")
    print(f"Original unique RGB colors: {np.unique(X, axis=0).shape[0]:,}")
    print("Training features: RGB pixel values only (no labels, no x/y coordinates).")

    results: list[tuple[int, np.ndarray, float, int, int]] = []

    for k in CLUSTER_COUNTS:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=3,
            max_iter=100,
            random_state=RANDOM_STATE,
        )
        model.fit(X)

        # Replace each pixel by the centroid RGB of the cluster it belongs to.
        segmented_flat = model.cluster_centers_[model.labels_]
        segmented = np.clip(np.rint(segmented_flat), 0, 255).astype(np.uint8)
        segmented = segmented.reshape(height, width, channels)

        # Count colors actually present after converting centroid values to uint8.
        reduced_colors = np.unique(segmented.reshape(-1, 3), axis=0).shape[0]
        results.append((k, segmented, float(model.inertia_), int(model.n_iter_), reduced_colors))

    print("\n=== K-Means color segmentation ===")
    print(f"{'k':>4} | {'Inertia':>15} | {'Iterations':>10} | {'Unique output colors':>21}")
    print("-" * 62)
    for k, _, inertia, n_iter, unique_colors in results:
        print(f"{k:>4} | {inertia:>15.2f} | {n_iter:>10} | {unique_colors:>21,}")

    # Display original image and the three color-quantized versions.
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    axes[0].imshow(image)
    axes[0].set_title(f"Original image\n{height} × {width} · RGB")
    axes[0].axis("off")

    for ax, (k, segmented, inertia, n_iter, unique_colors) in zip(axes[1:], results):
        ax.imshow(segmented)
        ax.set_title(
            f"K-Means color segmentation · k={k}\n"
            f"{unique_colors:,} output colors | {n_iter} iterations"
        )
        ax.axis("off")

    fig.suptitle("Image segmentation by clustering RGB pixels", fontsize=15)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved input image: {INPUT_PATH}")
    print(f"Saved comparison plot: {PLOT_PATH}")
    print("\nImportant: this is color segmentation, not semantic or instance segmentation.")


if __name__ == "__main__":
    main()
