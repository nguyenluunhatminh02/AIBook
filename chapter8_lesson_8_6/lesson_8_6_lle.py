from pathlib import Path
import json, csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll
from sklearn.manifold import LocallyLinearEmbedding, trustworthiness
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 1000
NOISE = 0.2
K_VALUES = [5, 10, 20, 40]


def generate_data(n_samples=N_SAMPLES, noise=NOISE, random_state=RANDOM_STATE):
    X, t = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
    return X, t


def fit_lle(X, k=10):
    model = LocallyLinearEmbedding(
        n_components=2,
        n_neighbors=k,
        random_state=RANDOM_STATE,
    )
    Z = model.fit_transform(X)
    return model, Z


def neighbor_overlap(X, Z, k=10):
    """Mean fraction of each point's k nearest neighbors retained after embedding."""
    # kneighbors() with X=None (default query = training data) already excludes
    # the point itself, so asking for k neighbors returns exactly the k true NNs.
    nn_x = NearestNeighbors(n_neighbors=k).fit(X)
    nn_z = NearestNeighbors(n_neighbors=k).fit(Z)
    ix = nn_x.kneighbors(return_distance=False)
    iz = nn_z.kneighbors(return_distance=False)
    values = [len(set(a).intersection(b)) / k for a, b in zip(ix, iz)]
    return float(np.mean(values))


def save_figures(X, t, X_projection, variants):
    # Figure 1: Original 3D Swiss roll.
    fig = plt.figure(figsize=(8.5, 6.2))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X[:, 0], X[:, 2], X[:, 1], c=t, s=9)
    ax.set(title='Original Swiss roll (3D)', xlabel='x', ylabel='z', zlabel='y')
    fig.tight_layout()
    fig.savefig(OUT / '01_original_swiss_roll_3d.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: naïve projection vs LLE embedding (book-aligned k=10).
    Z10 = variants[10]['embedding']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].scatter(X_projection[:, 0], X_projection[:, 1], c=t, s=9)
    axes[0].set(title='Naive projection: drop one coordinate', xlabel='x', ylabel='y')
    axes[1].scatter(Z10[:, 0], Z10[:, 1], c=t, s=9)
    axes[1].set(title='LLE unrolling (n_neighbors=10)', xlabel='LLE component 1', ylabel='LLE component 2')
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / '02_projection_vs_lle.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 3: Sensitivity to k.
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, k in zip(axes.ravel(), K_VALUES):
        Z = variants[k]['embedding']
        score = variants[k]['trustworthiness']
        ax.scatter(Z[:, 0], Z[:, 1], c=t, s=8)
        ax.set_title(f'LLE k={k} · trustworthiness={score:.3f}')
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.grid(alpha=0.18)
    fig.suptitle('Effect of the number of nearest neighbors')
    fig.tight_layout()
    fig.savefig(OUT / '03_lle_neighbors_sensitivity.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    # Figure 4: trustworthiness across k.
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    vals = [variants[k]['trustworthiness'] for k in K_VALUES]
    ax.plot(K_VALUES, vals, marker='o')
    ax.set(title='Local neighborhood trustworthiness', xlabel='n_neighbors (k)', ylabel='Trustworthiness')
    ax.set_xticks(K_VALUES)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / '04_trustworthiness_by_k.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    X, t = generate_data()
    X_projection = X[:, :2]  # drop the third coordinate, as a simple projection illustration
    variants = {}
    rows = []
    for k in K_VALUES:
        model, Z = fit_lle(X, k=k)
        tw = float(trustworthiness(X, Z, n_neighbors=10))
        overlap = neighbor_overlap(X, Z, k=10)
        variants[k] = {
            'embedding': Z,
            'trustworthiness': tw,
            'neighbor_overlap_at_10': overlap,
            'reconstruction_error': None,
        }
        rows.append({
            'n_neighbors': k,
            'trustworthiness_at_10': tw,
            'neighbor_overlap_at_10': overlap,
            'n_samples': len(X),
            'noise': NOISE,
        })

    save_figures(X, t, X_projection, variants)

    with (OUT / 'lle_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Keep the interactive payload compact: downsample to 700 points for browser rendering.
    idx = np.arange(min(700, len(X)))
    payload = {
        'meta': {
            'n_samples': int(len(X)),
            'noise': NOISE,
            'random_state': RANDOM_STATE,
            'note': 'Embeddings are precomputed with scikit-learn; the browser only visualizes them.',
        },
        't': np.round(t[idx], 5).tolist(),
        'projection': np.round(X_projection[idx], 5).tolist(),
        'variants': {
            str(k): {
                'embedding': np.round(variants[k]['embedding'][idx], 5).tolist(),
                'trustworthiness': round(variants[k]['trustworthiness'], 6),
                'neighbor_overlap_at_10': round(variants[k]['neighbor_overlap_at_10'], 6),
            } for k in K_VALUES
        }
    }
    (ROOT / 'lesson_8_6_solutions.json').write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')

    print('Lesson 8.6 — Locally Linear Embedding')
    print(f'Dataset: X={X.shape}; noise={NOISE}; random_state={RANDOM_STATE}')
    print('\nLLE neighbor sensitivity (trustworthiness evaluated at 10 neighbors)')
    for row in rows:
        print(f"k={row['n_neighbors']:>2} | trustworthiness={row['trustworthiness_at_10']:.6f} | neighbor overlap={row['neighbor_overlap_at_10']:.4f}")
    print('\nOutputs saved to:', OUT)


if __name__ == '__main__':
    main()
