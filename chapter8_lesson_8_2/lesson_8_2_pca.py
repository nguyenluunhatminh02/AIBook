from pathlib import Path
import json, csv, zipfile, textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.decomposition import PCA

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 500


def make_dataset():
    rng = np.random.default_rng(RANDOM_STATE)
    latent = rng.normal(size=(N_SAMPLES, 2))
    mixing = np.array([
        [2.0, 1.3, -0.7],
        [0.2, 0.8, 1.4],
    ])
    noise = rng.normal(scale=0.12, size=(N_SAMPLES, 3))
    return latent @ mixing + noise


def run_experiment(save=True):
    X = make_dataset()
    mean = X.mean(axis=0)
    X_centered = X - mean
    U, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)
    explained_variance = singular_values ** 2 / (len(X) - 1)
    explained_ratio = singular_values ** 2 / np.sum(singular_values ** 2)
    cumulative = np.cumsum(explained_ratio)
    components = Vt
    scores_manual = X_centered @ components.T

    pca = PCA(n_components=3)
    scores_sklearn = pca.fit_transform(X)
    # Compare principal axes as subspaces because the sign of a PC vector is arbitrary.
    axis_alignment = np.abs(np.sum(components * pca.components_, axis=1))
    score_abs_diff = np.max(np.abs(np.abs(scores_manual) - np.abs(scores_sklearn)))

    reconstruction_rows = []
    for d in (1, 2, 3):
        Wd = components[:d].T
        X_projected = X_centered @ Wd
        X_reconstructed = X_projected @ Wd.T + mean
        mse = float(np.mean((X - X_reconstructed) ** 2))
        reconstruction_rows.append({
            'n_components': d,
            'retained_variance_ratio': float(cumulative[d - 1]),
            'discarded_variance_ratio': float(1.0 - cumulative[d - 1]),
            'reconstruction_mse': mse,
            'reduced_shape': f'{X_projected.shape[0]}x{X_projected.shape[1]}',
        })

    if save:
        # Figure 1: the 3D data cloud and first two PC directions.
        fig = plt.figure(figsize=(9, 6.5))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=16, alpha=0.5)
        scale = 2.3
        for i, color, label in [(0, 'tab:red', 'PC1'), (1, 'tab:green', 'PC2')]:
            v = components[i]
            ax.quiver(*mean, *(v * scale), color=color, linewidth=3, arrow_length_ratio=0.12, label=label)
        ax.set_title('A 3D dataset with two dominant principal directions')
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.set_zlabel('Feature 3')
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / '01_dataset_and_principal_directions.png', dpi=170, bbox_inches='tight')
        plt.close(fig)

        # Figure 2: variance per PC and cumulative variance.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
        labels = [f'PC{i}' for i in range(1, len(explained_ratio) + 1)]
        axes[0].bar(labels, explained_ratio * 100)
        axes[0].set_title('Explained variance by component')
        axes[0].set_ylabel('Variance explained (%)')
        axes[0].set_ylim(0, 100)
        axes[0].grid(axis='y', alpha=0.25)
        axes[1].plot(range(1, len(cumulative) + 1), cumulative * 100, marker='o')
        axes[1].axhline(95, linestyle='--', linewidth=1.2, label='95% reference')
        axes[1].set_xticks([1, 2, 3])
        axes[1].set_xlabel('Number of retained components')
        axes[1].set_ylabel('Cumulative variance (%)')
        axes[1].set_title('Cumulative explained variance')
        axes[1].set_ylim(0, 105)
        axes[1].grid(alpha=0.25)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUT / '02_explained_variance.png', dpi=170, bbox_inches='tight')
        plt.close(fig)

        # Figure 3: projections onto the best axis and onto a low-variance axis.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].scatter(scores_manual[:, 0], np.zeros(len(X)), s=16, alpha=0.55)
        axes[0].set_title(f'Projection onto PC1 ({explained_ratio[0]*100:.1f}% variance)')
        axes[0].set_xlabel('PC1 score')
        axes[0].set_yticks([])
        axes[0].grid(axis='x', alpha=0.25)
        axes[1].scatter(scores_manual[:, 0], scores_manual[:, 2], s=16, alpha=0.55)
        axes[1].set_title(f'PC1 + PC3 ({(explained_ratio[0]+explained_ratio[2])*100:.1f}% variance)')
        axes[1].set_xlabel('PC1 score')
        axes[1].set_ylabel('PC3 score')
        axes[1].grid(alpha=0.25)
        fig.suptitle('Projection keeps the directions with the most variance')
        fig.tight_layout()
        fig.savefig(OUT / '03_projection_comparison.png', dpi=170, bbox_inches='tight')
        plt.close(fig)

        # Figure 4: reconstruction MSE versus dimensions retained.
        fig, ax = plt.subplots(figsize=(7.5, 4.7))
        ax.plot([r['n_components'] for r in reconstruction_rows],
                [r['reconstruction_mse'] for r in reconstruction_rows], marker='o', linewidth=2)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel('Number of retained components')
        ax.set_ylabel('Mean squared reconstruction error')
        ax.set_title('Reconstruction error decreases as components are retained')
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / '04_reconstruction_error.png', dpi=170, bbox_inches='tight')
        plt.close(fig)

        with (OUT / 'pca_variance_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['component', 'singular_value', 'explained_variance', 'explained_variance_ratio', 'cumulative_variance_ratio'])
            writer.writeheader()
            for i in range(3):
                writer.writerow({
                    'component': f'PC{i+1}',
                    'singular_value': float(singular_values[i]),
                    'explained_variance': float(explained_variance[i]),
                    'explained_variance_ratio': float(explained_ratio[i]),
                    'cumulative_variance_ratio': float(cumulative[i]),
                })
        with (OUT / 'pca_reconstruction_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(reconstruction_rows[0].keys()))
            writer.writeheader()
            writer.writerows(reconstruction_rows)

        payload = {
            'X': np.round(X[:240], 5).tolist(),
            'scores': np.round(scores_manual[:240], 5).tolist(),
            'explained_variance_ratio': np.round(explained_ratio, 8).tolist(),
            'cumulative_variance_ratio': np.round(cumulative, 8).tolist(),
            'reconstruction': reconstruction_rows,
            'n_samples': int(len(X)),
            'n_features': int(X.shape[1]),
            'mean': np.round(mean, 8).tolist(),
        }
        (BASE / 'lesson_8_2_solutions.json').write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')

    return {
        'X': X, 'mean': mean, 'X_centered': X_centered, 'U': U,
        'singular_values': singular_values, 'Vt': Vt,
        'explained_variance': explained_variance,
        'explained_ratio': explained_ratio, 'cumulative': cumulative,
        'scores_manual': scores_manual, 'scores_sklearn': scores_sklearn,
        'axis_alignment': axis_alignment, 'score_abs_diff': score_abs_diff,
        'reconstruction_rows': reconstruction_rows,
    }


def main():
    r = run_experiment(save=True)
    print('Lesson 8.2 — Principal Component Analysis (PCA)')
    print(f'Dataset shape: {r["X"].shape} (samples, original features)')
    print(f'Feature means after centering: {np.round(r["X_centered"].mean(axis=0), 10)}')
    print('\nExplained variance:')
    for i, ratio in enumerate(r['explained_ratio'], start=1):
        print(f'  PC{i}: {ratio*100:8.4f}% | cumulative: {r["cumulative"][i-1]*100:8.4f}%')
    print('\nReconstruction:')
    for row in r['reconstruction_rows']:
        print(f'  d={row["n_components"]}: shape={row["reduced_shape"]}, '
              f'retained={row["retained_variance_ratio"]*100:.4f}%, '
              f'MSE={row["reconstruction_mse"]:.8f}')
    print('\nManual SVD vs scikit-learn PCA:')
    print(f'  Absolute PC-axis alignment: {np.round(r["axis_alignment"], 10)}')
    print(f'  Max abs-score difference (sign-invariant check): {r["score_abs_diff"]:.3e}')
    print(f'\nSaved outputs to: {OUT}')

if __name__ == '__main__':
    main()
