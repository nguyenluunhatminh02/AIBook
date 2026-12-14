#!/usr/bin/env python3
"""Generate solution data for Lesson 9.1: Unsupervised Learning & Clustering Fundamentals.

Outputs:
- lesson_9_1_solutions.json: All data for the interactive HTML lesson
- outputs/*.png: 5 visualization plots
- outputs/sweep_k.csv: k-sweep metrics (inertia + silhouette)

Sections (mirrors the lesson blocks):
  9.1 K-Means on make_blobs(500, 3) WITHOUT labels; ARI computed post-fit only
  9.2 Lloyd's algorithm from scratch + comparison with scikit-learn
  9.3 Three initializations: random (bad seed=141) vs K-Means++ single vs K-Means++ n_init=10
  9.4 Sweep k=2..10: inertia + silhouette; silhouette_samples for k in {3,4,5,6}
  9.5 Three shape datasets: blobs / two moons / concentric circles (K-Means vs GMM/DBSCAN)

Run:
    python generate_solutions.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42


# ────────────────────────────────────────────────────────────────────
# 9.1 — K-Means without labels on make_blobs(500, 3)
# ────────────────────────────────────────────────────────────────────
def section_9_1():
    X, y_true = make_blobs(
        n_samples=500,
        centers=3,
        cluster_std=[0.8, 1.0, 0.7],
        random_state=RANDOM_STATE,
    )
    model = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
    cluster_ids = model.fit_predict(X)          # X only — y_true never passed
    ari = adjusted_rand_score(y_true, cluster_ids)
    sizes = [int((cluster_ids == c).sum()) for c in range(3)]
    truth_sizes = [int((y_true == c).sum()) for c in range(3)]

    print("=== 9.1 Dataset (hidden ground truth) ===")
    print(f"X shape: {X.shape}   y_true shape (kept hidden during training): {y_true.shape}")
    print(f"Ground-truth group sizes (evaluation only): {truth_sizes}")

    print("\n=== 9.1 Clustering result (trained on X only) ===")
    print(f"Discovered cluster IDs: {sorted(set(int(v) for v in cluster_ids))}")
    print(f"Cluster sizes: {sizes}")
    print("Centroids (learned from X):")
    for i, c in enumerate(model.cluster_centers_):
        print(f"  cluster {i}: [{c[0]: .4f}, {c[1]: .4f}]")
    print(f"Inertia: {model.inertia_:.4f}")
    print(f"Adjusted Rand Index (post-training evaluation only): {ari:.4f}")

    data = {
        "X": np.round(X, 4).tolist(),
        "y_true": y_true.tolist(),
        "cluster_ids": cluster_ids.tolist(),
        "centroids": np.round(model.cluster_centers_, 4).tolist(),
        "cluster_sizes": sizes,
        "truth_sizes": truth_sizes,
        "inertia": round(float(model.inertia_), 4),
        "ari": round(float(ari), 4),
        "n_iter": int(model.n_iter_),
    }

    # Plot: hidden ground truth vs discovered clusters
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis", s=18, alpha=0.8)
    axes[0].set_title("Hidden ground truth (evaluation only)")
    axes[1].scatter(X[:, 0], X[:, 1], c=cluster_ids, cmap="viridis", s=18, alpha=0.8)
    axes[1].scatter(
        model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
        marker="X", s=220, c="red", edgecolors="black", linewidths=1.0,
        label="Learned centroids",
    )
    axes[1].set_title(f"K-Means discovered (no labels) | ARI={ari:.4f}")
    axes[1].legend(loc="best")
    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)
    fig.savefig(OUT / "01_truth_vs_discovered.png", dpi=160)
    plt.close(fig)
    return X, y_true, data


# ────────────────────────────────────────────────────────────────────
# 9.2 — Lloyd's algorithm from scratch, compared with scikit-learn
# ────────────────────────────────────────────────────────────────────
def lloyd_from_scratch(X, k, init_centroids, max_iter=100, tol=1e-10):
    """Assign → update until centroids stop moving. Logs every iteration."""
    centroids = init_centroids.copy()
    history = []
    labels = None
    for it in range(1, max_iter + 1):
        # Assignment step: nearest centroid
        d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        # Update step: mean of assigned points
        new_centroids = np.vstack([
            X[labels == c].mean(axis=0) if np.any(labels == c) else centroids[c]
            for c in range(k)
        ])
        shift = float(np.abs(new_centroids - centroids).sum())
        centroids = new_centroids
        inertia = float(((X - centroids[labels]) ** 2).sum())
        sizes = [int((labels == c).sum()) for c in range(k)]
        history.append({
            "iter": it,
            "centroids": np.round(centroids, 4).tolist(),
            "inertia": round(inertia, 4),
            "cluster_sizes": sizes,
            "centroid_shift": round(shift, 6),
        })
        if shift < tol:
            break
    return centroids, labels, history


def section_9_2(X, y_true):
    k = 3
    rng = np.random.default_rng(7)
    init_idx = rng.choice(len(X), size=k, replace=False)
    init_centroids = X[init_idx].copy()

    final_c, labels, history = lloyd_from_scratch(X, k, init_centroids)
    scratch_inertia = history[-1]["inertia"]

    # scikit-learn given the SAME initial centroids (n_init=1, tol=0 → run to full convergence)
    sk = KMeans(n_clusters=k, init=init_centroids, n_init=1,
                random_state=RANDOM_STATE, max_iter=100, tol=0)
    sk_labels = sk.fit_predict(X)

    inertia_abs_diff = abs(scratch_inertia - float(sk.inertia_))
    ari_scratch_vs_sklearn = adjusted_rand_score(labels, sk_labels)
    ari_scratch_vs_truth = adjusted_rand_score(y_true, labels)

    print("\n=== 9.2 Lloyd from scratch (random init, 3 points, seed 7) ===")
    print("iter | inertia   | sizes      | centroids shifted")
    for h in history:
        print(f"  {h['iter']:2d} | {h['inertia']:9.4f} | {h['cluster_sizes']} | {h['centroid_shift']:.6f}")
    print(f"Iterations to converge: {len(history)}")
    print("\n=== 9.2 Scratch vs scikit-learn (same init centroids) ===")
    print(f"scratch inertia  = {scratch_inertia:.4f}")
    print(f"sklearn inertia  = {float(sk.inertia_):.4f}")
    print(f"|inertia_abs_diff| = {inertia_abs_diff:.6e}")
    print(f"ARI(scratch, sklearn) = {ari_scratch_vs_sklearn:.4f}")
    print(f"ARI(scratch, truth)   = {ari_scratch_vs_truth:.4f}")

    data = {
        "init_centroids": np.round(init_centroids, 4).tolist(),
        "init_indices": init_idx.tolist(),
        "iterations": history,
        "inertia_history": [h["inertia"] for h in history],
        "final_centroids": np.round(final_c, 4).tolist(),
        "labels": labels.tolist(),
        "scratch_inertia": scratch_inertia,
        "sklearn_inertia": round(float(sk.inertia_), 4),
        "inertia_abs_diff": float(inertia_abs_diff),
        "ari_scratch_vs_sklearn": round(float(ari_scratch_vs_sklearn), 4),
        "ari_scratch_vs_truth": round(float(ari_scratch_vs_truth), 4),
        "n_iterations": len(history),
    }

    # Plot: centroid path over iterations + inertia curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=14, alpha=0.5)
    colors = ["#d62728", "#1f77b4", "#2ca02c"]
    for c in range(k):
        path = np.array([h["centroids"][c] for h in history])
        axes[0].plot(path[:, 0], path[:, 1], "--o", color=colors[c], ms=4,
                     lw=1.4, label=f"centroid {c} path")
        axes[0].scatter(path[0, 0], path[0, 1], marker="s", s=90,
                        edgecolors="black", color=colors[c], zorder=5)
        axes[0].scatter(path[-1, 0], path[-1, 1], marker="*", s=200,
                        edgecolors="black", color=colors[c], zorder=5)
    axes[0].set_title("Centroid paths (square=start, star=final)")
    axes[0].legend(fontsize=8, loc="best")
    axes[1].plot(range(1, len(history) + 1), [h["inertia"] for h in history],
                 "o-", color="#1f77b4")
    axes[1].set_xlabel("Lloyd iteration")
    axes[1].set_ylabel("Inertia")
    axes[1].set_title("Inertia decreases monotonically")
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax is axes[0]:
            ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
    fig.savefig(OUT / "02_lloyd_iterations.png", dpi=160)
    plt.close(fig)
    return data


# ────────────────────────────────────────────────────────────────────
# 9.3 — Three initializations: random bad seed=141 vs K-Means++ ×1 vs ×10
# ────────────────────────────────────────────────────────────────────
def kmeanspp_select(X, k, seed):
    """Classic K-Means++ seeding; returns chosen point indices (for display)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    chosen = [int(rng.integers(n))]
    d2 = ((X - X[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < k:
        probs = d2 / d2.sum()
        idx = int(rng.choice(n, p=probs))
        chosen.append(idx)
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(axis=1))
    return chosen


def section_9_3(X, y_true):
    # (a) random init — deliberately bad seed (scanned: seed 141 puts two
    #     centroids in the same blob, so one blob is split and another merged)
    rand_model = KMeans(n_clusters=3, init="random", n_init=1, random_state=141)
    rand_labels = rand_model.fit_predict(X)

    # (b) K-Means++ single run (our own selector → indices are known)
    pp_idx = kmeanspp_select(X, 3, seed=42)
    pp_model = KMeans(n_clusters=3, init=X[pp_idx], n_init=1, random_state=42)
    pp_labels = pp_model.fit_predict(X)

    # (c) K-Means++ with n_init=10 (scikit-learn default practice)
    pp10 = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
    pp10_labels = pp10.fit_predict(X)

    rand_in = float(rand_model.inertia_)
    pp_in = float(pp_model.inertia_)
    pp10_in = float(pp10.inertia_)
    inertia_reduction_pct = (rand_in - pp10_in) / rand_in * 100.0

    print("\n=== 9.3 Three initializations (k=3) ===")
    print(f"(a) random init seed=141     : inertia={rand_in:10.4f}  "
          f"ARI={adjusted_rand_score(y_true, rand_labels):.4f}")
    print(f"(b) K-Means++ single (seed 42): inertia={pp_in:10.4f}  "
          f"ARI={adjusted_rand_score(y_true, pp_labels):.4f}  chosen idx={pp_idx}")
    print(f"(c) K-Means++ n_init=10     : inertia={pp10_in:10.4f}  "
          f"ARI={adjusted_rand_score(y_true, pp10_labels):.4f}")
    print(f"Inertia reduction (a→c): {inertia_reduction_pct:.2f}%")

    def pack(model, labels, extra=None):
        d = {
            "centroids": np.round(model.cluster_centers_, 4).tolist(),
            "cluster_sizes": [int((labels == c).sum()) for c in range(3)],
            "inertia": round(float(model.inertia_), 4),
            "ari": round(float(adjusted_rand_score(y_true, labels)), 4),
            "labels": labels.tolist(),
        }
        if extra:
            d.update(extra)
        return d

    data = {
        "random_bad_seed": pack(rand_model, rand_labels, {"seed": 141}),
        "kpp_single": pack(pp_model, pp_labels,
                           {"chosen_indices": pp_idx, "seed": 42}),
        "kpp_10runs": pack(pp10, pp10_labels, {"n_init": 10, "seed": 42}),
        "inertia_reduction_pct": round(inertia_reduction_pct, 2),
        "inertias": [round(rand_in, 4), round(pp_in, 4), round(pp10_in, 4)],
    }

    # Plot: three initializations side by side
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    panels = [
        (rand_labels, rand_model.cluster_centers_, f"random seed=141\ninertia={rand_in:.1f}"),
        (pp_labels, pp_model.cluster_centers_, f"K-Means++ single\ninertia={pp_in:.1f}"),
        (pp10_labels, pp10.cluster_centers_, f"K-Means++ n_init=10\ninertia={pp10_in:.1f}"),
    ]
    for ax, (lbl, ctr, title) in zip(axes, panels):
        ax.scatter(X[:, 0], X[:, 1], c=lbl, cmap="viridis", s=14, alpha=0.75)
        ax.scatter(ctr[:, 0], ctr[:, 1], marker="X", s=200, c="red",
                   edgecolors="black", linewidths=1.0)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)
    # mark the K-Means++ chosen points on middle panel
    axes[1].scatter(X[pp_idx, 0], X[pp_idx, 1], facecolors="none",
                    edgecolors="black", s=140, linewidths=1.6, label="chosen init")
    axes[1].legend(fontsize=8, loc="best")
    fig.savefig(OUT / "03_initialization_comparison.png", dpi=160)
    plt.close(fig)
    return data


# ────────────────────────────────────────────────────────────────────
# 9.4 — Sweep k = 2..10: inertia + silhouette
# ────────────────────────────────────────────────────────────────────
def section_9_4(X):
    ks, inertias, sils = [], [], []
    samples = {}
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        lbl = m.fit_predict(X)
        s = float(silhouette_score(X, lbl))
        ks.append(k)
        inertias.append(round(float(m.inertia_), 4))
        sils.append(round(s, 4))
        if k in (3, 4, 5, 6):
            samples[str(k)] = [round(float(v), 4) for v in silhouette_samples(X, lbl)]

    best_idx = int(np.argmax(sils))
    best_k = ks[best_idx]

    print("\n=== 9.4 Sweep k = 2..10 ===")
    print("  k |     inertia | silhouette")
    for k, i, s in zip(ks, inertias, sils):
        mark = "  <-- best silhouette" if k == best_k else ""
        print(f"{k:3d} | {i:11.4f} | {s:.4f}{mark}")
    print(f"best_silhouette_k = {best_k} (silhouette = {sils[best_idx]:.4f})")

    # CSV
    with open(OUT / "sweep_k.csv", "w", encoding="utf-8") as f:
        f.write("k,inertia,silhouette\n")
        for k, i, s in zip(ks, inertias, sils):
            f.write(f"{k},{i},{s}\n")

    # Plot: inertia elbow + silhouette curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    axes[0].plot(ks, inertias, "o-", color="#1f77b4")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
    axes[0].set_title("Inertia always falls — elbow around k=3")
    axes[1].plot(ks, sils, "o-", color="#ff7f0e")
    axes[1].axvline(best_k, ls="--", color="#2ca02c",
                    label=f"best k = {best_k} ({sils[best_idx]:.4f})")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette peaks at the true k")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xticks(ks)
    fig.savefig(OUT / "04_k_sweep.png", dpi=160)
    plt.close(fig)

    return {
        "ks": ks,
        "inertias": inertias,
        "silhouettes": sils,
        "best_silhouette_k": best_k,
        "best_silhouette": sils[best_idx],
        "silhouette_samples": samples,
    }


# ────────────────────────────────────────────────────────────────────
# 9.5 — Three shape datasets: blobs / two moons / concentric circles
# ────────────────────────────────────────────────────────────────────
def section_9_5():
    # (a) ellipsoidal (anisotropic) blobs
    Xb, yb = make_blobs(n_samples=500, centers=3, cluster_std=1.0,
                        random_state=RANDOM_STATE)
    transform = np.array([[0.6, -0.64], [-0.4, 0.85]])
    Xb = Xb @ transform
    km_b = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
    km_b_lbl = km_b.fit_predict(Xb)
    gmm = GaussianMixture(n_components=3, covariance_type="full",
                          random_state=RANDOM_STATE)
    gmm_lbl = gmm.fit_predict(Xb)

    # (b) two moons
    Xm, ym = make_moons(n_samples=500, noise=0.05, random_state=RANDOM_STATE)
    km_m = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    km_m_lbl = km_m.fit_predict(Xm)
    db_m = DBSCAN(eps=0.2, min_samples=5)
    db_m_lbl = db_m.fit_predict(Xm)

    # (c) concentric circles
    Xc, yc = make_circles(n_samples=500, noise=0.05, factor=0.5,
                          random_state=RANDOM_STATE)
    km_c = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    km_c_lbl = km_c.fit_predict(Xc)
    db_c = DBSCAN(eps=0.15, min_samples=5)
    db_c_lbl = db_c.fit_predict(Xc)

    ari = adjusted_rand_score
    table = [
        {"model": "K-Means", "blobs": round(float(ari(yb, km_b_lbl)), 4),
         "moons": round(float(ari(ym, km_m_lbl)), 4),
         "circles": round(float(ari(yc, km_c_lbl)), 4)},
        {"model": "GMM", "blobs": round(float(ari(yb, gmm_lbl)), 4),
         "moons": None, "circles": None},
        {"model": "DBSCAN", "blobs": None,
         "moons": round(float(ari(ym, db_m_lbl)), 4),
         "circles": round(float(ari(yc, db_c_lbl)), 4)},
    ]

    print("\n=== 9.5 Shape datasets: ARI table ===")
    print(f"{'model':8s} | {'blobs':>7s} | {'moons':>7s} | {'circles':>7s}")
    for r in table:
        def f(v): return f"{v:7.4f}" if v is not None else "   n/a "
        print(f"{r['model']:8s} | {f(r['blobs'])} | {f(r['moons'])} | {f(r['circles'])}")
    print(f"DBSCAN moons: {int((db_m_lbl == -1).sum())} noise pts; "
          f"circles: {int((db_c_lbl == -1).sum())} noise pts")

    datasets = [
        {"key": "blobs", "name": "Ellipsoidal blobs", "X": np.round(Xb, 4).tolist(),
         "y_true": yb.tolist(),
         "runs": [{"name": "K-Means (k=3)", "labels": km_b_lbl.tolist(),
                   "ari": table[0]["blobs"]},
                  {"name": "GMM (k=3, full)", "labels": gmm_lbl.tolist(),
                   "ari": table[1]["blobs"]}]},
        {"key": "moons", "name": "Two moons", "X": np.round(Xm, 4).tolist(),
         "y_true": ym.tolist(),
         "runs": [{"name": "K-Means (k=2)", "labels": km_m_lbl.tolist(),
                   "ari": table[0]["moons"]},
                  {"name": "DBSCAN (eps=0.2, min_samples=5)",
                   "labels": db_m_lbl.tolist(), "ari": table[2]["moons"]}]},
        {"key": "circles", "name": "Concentric circles", "X": np.round(Xc, 4).tolist(),
         "y_true": yc.tolist(),
         "runs": [{"name": "K-Means (k=2)", "labels": km_c_lbl.tolist(),
                   "ari": table[0]["circles"]},
                  {"name": "DBSCAN (eps=0.15, min_samples=5)",
                   "labels": db_c_lbl.tolist(), "ari": table[2]["circles"]}]},
    ]

    # Plot: 3 rows × 2 columns (truth | model)
    fig, axes = plt.subplots(3, 2, figsize=(11, 14), constrained_layout=True)
    for r, ds in enumerate(datasets):
        Xs = np.array(ds["X"])
        axes[r, 0].scatter(Xs[:, 0], Xs[:, 1], c=ds["y_true"], cmap="viridis",
                           s=12, alpha=0.8)
        axes[r, 0].set_title(f"{ds['name']} — ground truth")
        for c, run in enumerate(ds["runs"]):
            col = 1
            axes[r, col].scatter(Xs[:, 0], Xs[:, 1], c=run["labels"],
                                 cmap="viridis", s=12, alpha=0.8)
            axes[r, col].set_title(f"{run['name']} | ARI={run['ari']:.4f}")
    for ax in axes.ravel():
        ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.grid(alpha=0.2)
    fig.savefig(OUT / "05_shape_comparison.png", dpi=160)
    plt.close(fig)

    return {"datasets": datasets, "ari_table": table}


# ────────────────────────────────────────────────────────────────────
def main():
    X, y_true, s91 = section_9_1()
    s92 = section_9_2(X, y_true)
    s93 = section_9_3(X, y_true)
    s94 = section_9_4(X)
    s95 = section_9_5()

    solutions = {
        "meta": {
            "lesson": "9.1",
            "title": "Unsupervised Learning & Clustering Fundamentals",
            "dataset": "make_blobs(n_samples=500, centers=3, cluster_std=[0.8, 1.0, 0.7], random_state=42)",
            "n_samples": 500,
            "n_features": 2,
            "random_state": 42,
            "sklearn_note": "All numbers generated offline with scikit-learn; browser never calls .fit().",
        },
        "kmeans_basic": s91,
        "lloyd": s92,
        "initialization": s93,
        "k_sweep": s94,
        "shapes": s95,
    }

    json_path = BASE / "lesson_9_1_solutions.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(solutions, f, ensure_ascii=False, separators=(",", ": "))
    size = json_path.stat().st_size
    print(f"\nSaved: lesson_9_1_solutions.json ({size} bytes)")
    print(f"Saved 5 plots + sweep_k.csv to outputs/")


if __name__ == "__main__":
    main()
