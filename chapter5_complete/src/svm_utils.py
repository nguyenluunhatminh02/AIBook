from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def output_dir():
    path = Path(__file__).resolve().parents[1] / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_decision_boundary(ax, model, X, y, title, resolution=250):
    x_min = X[:, 0].min() - 0.6
    x_max = X[:, 0].max() + 0.6
    y_min = X[:, 1].min() - 0.6
    y_max = X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                         np.linspace(y_min, y_max, resolution))
    grid = np.c_[xx.ravel(), yy.ravel()]
    scores = model.decision_function(grid).reshape(xx.shape)
    ax.contourf(xx, yy, scores > 0, alpha=0.15, levels=[-0.5, 0.5, 1.5])
    ax.contour(xx, yy, scores, levels=[-1, 0, 1],
               linestyles=['--', '-', '--'], linewidths=[1, 2, 1])
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k', s=28)
    ax.set_title(title)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')


def savefig(fig, name):
    path = output_dir() / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path
