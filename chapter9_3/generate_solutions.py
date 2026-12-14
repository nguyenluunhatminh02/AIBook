"""Chapter 9, Lesson 3: K-Means initialization and local optima.

Run:
    python generate_solutions.py

Produces lesson_9_3_solutions.json, outputs/*.csv and outputs/*.png for
interactive_lesson_9_3.html. The browser only renders precomputed results
(no .fit() in JS).

Experiments covered (keys in the JSON):
  s91  K-Means on make_blobs(500, 3) — fit on X only, ARI computed post-fit
  s92  Lloyd's algorithm from scratch — inertia_history + sklearn comparison
  s93  Three initializations: unlucky random (seed=70) vs K-Means++ vs
       K-Means++ with n_init=10 — inertia_reduction_pct, chosen indices
  s94  Sweep k=2..10 (inertia + silhouette), best_silhouette_k,
       silhouette_samples for k in {3,4,5,6}
  s95  K-Means vs GMM/DBSCAN on ellipsoidal blobs, two moons, circles
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

FloatArray = NDArray[np.float64]

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "outputs"
OUTDIR.mkdir(exist_ok=True)
JSON_PATH = HERE / "lesson_9_3_solutions.json"


def kmeans_plus_plus_init(
    X: FloatArray,
    n_clusters: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, list[int]]:
    """Basic K-Means++ seeding: first center uniform, later centers
    proportional to squared distance from the nearest chosen center."""
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2D array")
    if not 1 <= n_clusters <= len(X):
        raise ValueError("n_clusters must be between 1 and len(X)")

    selected_indices = [int(rng.integers(len(X)))]
    while len(selected_indices) < n_clusters:
        chosen = X[np.asarray(selected_indices)]
        squared_distances = np.sum(
            (X[:, np.newaxis, :] - chosen[np.newaxis, :, :]) ** 2, axis=2
        )
        closest = np.min(squared_distances, axis=1)
        total = float(closest.sum())
        if total <= 0:
            remaining = [i for i in range(len(X)) if i not in selected_indices]
            selected_indices.append(int(rng.choice(remaining)))
            continue
        probabilities = closest / total
        selected_indices.append(int(rng.choice(len(X), p=probabilities)))
    return X[np.asarray(selected_indices)].copy(), selected_indices


def lloyd_from_scratch(
    X: FloatArray,
    init_centroids: FloatArray,
    max_iter: int = 100,
) -> tuple[FloatArray, FloatArray, list[float], list[list[list[float]]]]:
    """Lloyd's algorithm: assign → update until centroids stop moving."""
    centroids = np.asarray(init_centroids, dtype=np.float64).copy()
    inertia_history: list[float] = []
    centroid_paths: list[list[list[float]]] = [np.round(centroids, 4).tolist()]
    for _ in range(max_iter):
        d2 = np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1)
        inertia_history.append(float(d2[np.arange(len(X)), labels].sum()))
        new_centroids = np.array(
            [
                X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
                for j in range(len(centroids))
            ],
            dtype=np.float64,
        )
        centroid_paths.append(np.round(new_centroids, 4).tolist())
        if np.allclose(new_centroids, centroids, atol=1e-10):
            centroids = new_centroids
            break
        centroids = new_centroids
    d2 = np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
    labels = np.argmin(d2, axis=1)
    return labels, centroids, inertia_history, centroid_paths


def round_list(a: NDArray, nd: int = 4) -> list:
    return np.round(a, nd).tolist()


def main() -> None:
    print("=== Lesson 9.3 · generate_solutions ===")

    # ── 9.1 · K-Means on make_blobs(500, 3), labels never passed to fit ──
    X1, y1 = make_blobs(
        n_samples=500, centers=3, cluster_std=[1.0, 1.2, 0.8], random_state=42
    )
    km91 = KMeans(
        n_clusters=3, init="k-means++", n_init=10, random_state=42, algorithm="lloyd"
    ).fit(X1)
    ari91 = float(adjusted_rand_score(y1, km91.labels_))
    s91 = {
        "n_samples": 500,
        "k": 3,
        "inertia": round(float(km91.inertia_), 4),
        "n_iter": int(km91.n_iter_),
        "ari_post_fit": round(ari91, 4),
        "cluster_sizes": [int((km91.labels_ == i).sum()) for i in range(3)],
        "centroids": round_list(km91.cluster_centers_),
        "labels": km91.labels_.tolist(),
        "true_labels": y1.tolist(),
        "points": round_list(X1),
    }
    print(f"\n[9.1] X shape={X1.shape}  inertia={s91['inertia']:.4f}  "
          f"ARI(post-fit)={ari91:.4f}  sizes={s91['cluster_sizes']}")

    # ── 9.2 · Lloyd from scratch vs sklearn on the same data ──
    rng92 = np.random.default_rng(42)
    init92, _ = kmeans_plus_plus_init(X1, 3, rng92)
    labels_s, cent_s, inertia_hist, cent_paths = lloyd_from_scratch(X1, init92)
    km92 = KMeans(
        n_clusters=3, init=init92, n_init=1, algorithm="lloyd", random_state=0
    ).fit(X1)
    inertia_abs_diff = abs(float(inertia_hist[-1]) - float(km92.inertia_))
    ari_scratch_vs_sklearn = float(adjusted_rand_score(labels_s, km92.labels_))
    s92 = {
        "init_centroids": round_list(init92),
        "inertia_history": [round(v, 4) for v in inertia_hist],
        "final_centroids_scratch": round_list(cent_s),
        "final_centroids_sklearn": round_list(km92.cluster_centers_),
        "inertia_scratch": round(float(inertia_hist[-1]), 4),
        "inertia_sklearn": round(float(km92.inertia_), 4),
        "inertia_abs_diff": round(inertia_abs_diff, 6),
        "ari_scratch_vs_sklearn": round(ari_scratch_vs_sklearn, 6),
        "n_iterations": len(inertia_hist),
        "labels_scratch": labels_s.tolist(),
        "labels_sklearn": km92.labels_.tolist(),
        "points": round_list(X1),
        "centroid_paths": cent_paths,
    }
    print(f"[9.2] Lloyd iters={s92['n_iterations']}  "
          f"inertia_scratch={s92['inertia_scratch']:.4f}  "
          f"inertia_sklearn={s92['inertia_sklearn']:.4f}  "
          f"|diff|={inertia_abs_diff:.6f}  "
          f"ARI(scratch,sklearn)={ari_scratch_vs_sklearn:.6f}")

    # ── 9.3 · Three initializations (core of this lesson) ──
    centers93 = np.array(
        [[-3.0, 3.0], [-3.0, 2.0], [-3.0, 1.0], [-1.0, 2.0], [0.0, 2.0]],
        dtype=np.float64,
    )
    X3, _y3 = make_blobs(
        n_samples=[100, 100, 100, 100, 100],
        centers=centers93,
        cluster_std=[0.28, 0.28, 0.28, 0.32, 0.32],
        random_state=42,
    )
    k93 = 5
    random_bad = KMeans(
        n_clusters=k93, init="random", n_init=1, random_state=70, algorithm="lloyd"
    ).fit(X3)
    kpp_init, chosen_indices = kmeans_plus_plus_init(
        X3, k93, np.random.default_rng(42)
    )
    custom_kpp = KMeans(
        n_clusters=k93, init=kpp_init, n_init=1, algorithm="lloyd"
    ).fit(X3)
    robust = KMeans(
        n_clusters=k93, init="k-means++", n_init=10, random_state=42,
        algorithm="lloyd",
    ).fit(X3)
    reduction_pct = (
        (random_bad.inertia_ - robust.inertia_) / random_bad.inertia_ * 100
    )

    def pack(m: KMeans) -> dict:
        return {
            "inertia": round(float(m.inertia_), 4),
            "n_iter": int(m.n_iter_),
            "cluster_sizes": [
                int((m.labels_ == i).sum()) for i in range(k93)
            ],
            "centroids": round_list(m.cluster_centers_),
            "labels": m.labels_.tolist(),
        }

    s93 = {
        "k": k93,
        "n_samples": int(len(X3)),
        "points": round_list(X3),
        "random_bad": {**pack(random_bad), "seed": 70, "n_init": 1,
                       "init_kind": "random"},
        "kpp_single": {**pack(custom_kpp), "n_init": 1, "init_kind": "k-means++",
                       "chosen_indices": chosen_indices,
                       "initial_centroids": round_list(kpp_init)},
        "kpp_10": {**pack(robust), "seed": 42, "n_init": 10,
                   "init_kind": "k-means++"},
        "inertia_reduction_pct": round(float(reduction_pct), 2),
    }
    print(f"[9.3] random(seed=70) inertia={s93['random_bad']['inertia']:.4f}  "
          f"kpp+1 inertia={s93['kpp_single']['inertia']:.4f}  "
          f"kpp n_init=10 inertia={s93['kpp_10']['inertia']:.4f}  "
          f"reduction={reduction_pct:.2f}%  "
          f"chosen={chosen_indices}")

    # ── 9.4 · Sweep k = 2..10 on the 500-sample blob data ──
    sweep = []
    sil_samples: dict[str, list[float]] = {}
    for k in range(2, 11):
        km = KMeans(
            n_clusters=k, init="k-means++", n_init=10, random_state=42,
            algorithm="lloyd",
        ).fit(X1)
        sil = float(silhouette_score(X1, km.labels_))
        sweep.append({
            "k": k,
            "inertia": round(float(km.inertia_), 4),
            "silhouette": round(sil, 4),
            "n_iter": int(km.n_iter_),
        })
        if k in (3, 4, 5, 6):
            sil_samples[str(k)] = [
                round(v, 4) for v in silhouette_samples(X1, km.labels_)
            ]
    best_silhouette_k = max(sweep, key=lambda r: r["silhouette"])["k"]
    s94 = {
        "sweep": sweep,
        "best_silhouette_k": best_silhouette_k,
        "best_silhouette": max(r["silhouette"] for r in sweep),
        "silhouette_samples": sil_samples,
        "points": round_list(X1),
        "true_labels": y1.tolist(),
    }
    print(f"[9.4] best_silhouette_k={best_silhouette_k}  "
          f"best={s94['best_silhouette']:.4f}  "
          f"inertia(k=2)={sweep[0]['inertia']:.1f} → "
          f"inertia(k=10)={sweep[-1]['inertia']:.1f}")

    # ── 9.5 · Three datasets: K-Means vs GMM / DBSCAN ──
    # (a) ellipsoidal blobs → K-Means vs GaussianMixture
    Xe, ye = make_blobs(
        n_samples=500, centers=3, cluster_std=[1.2, 1.8, 0.6], random_state=42
    )
    shear = np.array([[1.0, 0.6], [0.0, 1.0]])
    Xe = Xe @ shear.T
    km_e = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Xe)
    gmm_e = GaussianMixture(
        n_components=3, covariance_type="full", random_state=42, n_init=1
    ).fit(Xe)
    gmm_labels = gmm_e.predict(Xe)

    # (b) two moons → K-Means vs DBSCAN
    Xm, ym = make_moons(n_samples=500, noise=0.05, random_state=42)
    km_m = KMeans(n_clusters=2, n_init=10, random_state=42).fit(Xm)
    db_m = DBSCAN(eps=0.25, min_samples=5).fit(Xm)

    # (c) concentric circles → K-Means vs DBSCAN
    Xc, yc = make_circles(
        n_samples=500, noise=0.05, factor=0.5, random_state=42
    )
    km_c = KMeans(n_clusters=2, n_init=10, random_state=42).fit(Xc)
    db_c = DBSCAN(eps=0.15, min_samples=5).fit(Xc)

    s95 = {
        "datasets": [
            {
                "id": "ellipsoidal",
                "name": "Ellipsoidal blobs",
                "method_a": "K-Means",
                "method_b": "GMM",
                "ari_a": round(float(adjusted_rand_score(ye, km_e.labels_)), 4),
                "ari_b": round(float(adjusted_rand_score(ye, gmm_labels)), 4),
                "points": round_list(Xe),
                "labels_a": km_e.labels_.tolist(),
                "labels_b": gmm_labels.tolist(),
                "true_labels": ye.tolist(),
            },
            {
                "id": "moons",
                "name": "Two moons",
                "method_a": "K-Means",
                "method_b": "DBSCAN",
                "ari_a": round(float(adjusted_rand_score(ym, km_m.labels_)), 4),
                "ari_b": round(float(adjusted_rand_score(ym, db_m.labels_)), 4),
                "points": round_list(Xm),
                "labels_a": km_m.labels_.tolist(),
                "labels_b": db_m.labels_.tolist(),
                "true_labels": ym.tolist(),
            },
            {
                "id": "circles",
                "name": "Concentric circles",
                "method_a": "K-Means",
                "method_b": "DBSCAN",
                "ari_a": round(float(adjusted_rand_score(yc, km_c.labels_)), 4),
                "ari_b": round(float(adjusted_rand_score(yc, db_c.labels_)), 4),
                "points": round_list(Xc),
                "labels_a": km_c.labels_.tolist(),
                "labels_b": db_c.labels_.tolist(),
                "true_labels": yc.tolist(),
            },
        ]
    }
    for d in s95["datasets"]:
        print(f"[9.5] {d['name']:22s} ARI {d['method_a']}={d['ari_a']:.4f}  "
              f"{d['method_b']}={d['ari_b']:.4f}")

    payload = {
        "meta": {
            "lesson": "9.3",
            "title": "K-Means Initialization & Local Optima",
            "generated_by": "generate_solutions.py",
            "sklearn_seed_note": "all random_state / seed values fixed in script",
        },
        "s91": s91,
        "s92": s92,
        "s93": s93,
        "s94": s94,
        "s95": s95,
    }
    JSON_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"\nSaved: {JSON_PATH.name} ({JSON_PATH.stat().st_size} bytes)")

    # ── CSV ──
    csv_path = OUTDIR / "metrics.csv"
    lines = ["section,method,metric,value"]
    lines.append(f"s93,random seed=70,inertia,{s93['random_bad']['inertia']}")
    lines.append(f"s93,k-means++ 1 run,inertia,{s93['kpp_single']['inertia']}")
    lines.append(f"s93,k-means++ 10 runs,inertia,{s93['kpp_10']['inertia']}")
    lines.append(f"s93,k-means++ 10 runs,inertia_reduction_pct,{s93['inertia_reduction_pct']}")
    lines.append(f"s91,k-means++ n_init=10,inertia,{s91['inertia']}")
    lines.append(f"s91,k-means++ n_init=10,ari_post_fit,{s91['ari_post_fit']}")
    lines.append(f"s92,lloyd scratch,inertia,{s92['inertia_scratch']}")
    lines.append(f"s92,sklearn lloyd,inertia,{s92['inertia_sklearn']}")
    lines.append(f"s92,comparison,inertia_abs_diff,{s92['inertia_abs_diff']}")
    lines.append(f"s92,comparison,ari_scratch_vs_sklearn,{s92['ari_scratch_vs_sklearn']}")
    for row in sweep:
        lines.append(f"s94,k={row['k']},inertia,{row['inertia']}")
        lines.append(f"s94,k={row['k']},silhouette,{row['silhouette']}")
    lines.append(f"s94,sweep,best_silhouette_k,{best_silhouette_k}")
    for d in s95["datasets"]:
        lines.append(f"s95,{d['id']},ari_{d['method_a']},{d['ari_a']}")
        lines.append(f"s95,{d['id']},ari_{d['method_b']},{d['ari_b']}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: outputs/{csv_path.name} ({len(lines) - 1} data rows)")

    # ── PNG 1: three initializations ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    models = [
        ("Random init · 1 run (seed=70)", random_bad),
        ("K-Means++ seed · 1 run", custom_kpp),
        ("K-Means++ · 10 runs", robust),
    ]
    for ax, (name, model) in zip(axes, models):
        ax.scatter(X3[:, 0], X3[:, 1], c=model.labels_, cmap="tab10",
                   s=16, alpha=0.75)
        ax.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                   marker="X", s=190, c="black", edgecolors="white",
                   linewidths=1.2, label="Centroids")
        ax.set_title(f"{name}\nInertia = {model.inertia_:.1f}")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
    fig.suptitle("Same data and k=5, different centroid initialization",
                 fontsize=14)
    fig.savefig(OUTDIR / "01_initialization_comparison.png", dpi=160)
    plt.close(fig)

    # ── PNG 2: Lloyd inertia history ──
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    xs = range(1, len(inertia_hist) + 1)
    ax.plot(xs, inertia_hist, marker="o", color="#1f77b4",
            label="Lloyd (scratch)")
    ax.axhline(km92.inertia_, ls="--", color="#ff7f0e",
               label=f"sklearn final = {km92.inertia_:.4f}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Inertia")
    ax.set_title("Lloyd's algorithm — inertia decreases monotonically")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(OUTDIR / "02_lloyd_inertia_history.png", dpi=160)
    plt.close(fig)

    # ── PNG 3: k sweep inertia + silhouette ──
    fig, ax1 = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ks = [r["k"] for r in sweep]
    inertias = [r["inertia"] for r in sweep]
    sils = [r["silhouette"] for r in sweep]
    ax1.plot(ks, inertias, marker="o", color="#1f77b4", label="Inertia")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(ks, sils, marker="s", color="#ff7f0e", label="Silhouette")
    ax2.set_ylabel("Silhouette", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax1.axvline(best_silhouette_k, ls=":", color="#2ca02c",
                label=f"best silhouette k={best_silhouette_k}")
    ax1.set_title("k sweep 2..10 — inertia vs silhouette")
    ax1.grid(alpha=0.3)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.savefig(OUTDIR / "03_k_sweep.png", dpi=160)
    plt.close(fig)

    # ── PNG 4: three-dataset ARI comparison ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    for ax, d in zip(axes, s95["datasets"]):
        names = [d["method_a"], d["method_b"]]
        vals = [d["ari_a"], d["ari_b"]]
        bars = ax.bar(names, vals, color=["#1f77b4", "#ff7f0e"], width=0.55)
        ax.set_ylim(0, 1.05)
        ax.set_title(d["name"])
        ax.set_ylabel("ARI (vs true labels)")
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                    ha="center", fontsize=10)
    fig.suptitle("K-Means vs GMM / DBSCAN — Adjusted Rand Index", fontsize=13)
    fig.savefig(OUTDIR / "04_dataset_ari_comparison.png", dpi=160)
    plt.close(fig)

    print("Saved 4 plots to outputs/")


if __name__ == "__main__":
    main()
