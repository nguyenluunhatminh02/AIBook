#!/usr/bin/env python3
"""Chapter 8, Lesson 8.7: MDS, Isomap, t-SNE, and LDA.

Runs offline using scikit-learn's built-in Swiss Roll and Iris datasets.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import make_swiss_roll, load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import MDS, Isomap, TSNE, LocallyLinearEmbedding, trustworthiness
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def fit_swiss_roll_methods(n_samples: int = 500):
    X, t = make_swiss_roll(n_samples=n_samples, noise=0.2, random_state=RANDOM_STATE)
    models = {
        "MDS": MDS(n_components=2, metric=True, n_init=1, max_iter=100,
                   normalized_stress="auto", random_state=RANDOM_STATE,
                   init="random"),
        "Isomap": Isomap(n_neighbors=10, n_components=2),
        "t-SNE": TSNE(n_components=2, perplexity=30, init="pca",
                      learning_rate="auto", max_iter=1000,
                      random_state=RANDOM_STATE),
        "LLE": LocallyLinearEmbedding(n_neighbors=10, n_components=2,
                                      method="standard", random_state=RANDOM_STATE),
    }
    embeddings = {}
    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Z = model.fit_transform(X)
        elapsed = time.perf_counter() - start
        embeddings[name] = Z
        trust = trustworthiness(X, Z, n_neighbors=10)
        row = {"method": name, "fit_seconds": elapsed,
               "trustworthiness_at_10": trust}
        if name == "MDS":
            stress = getattr(model, "stress_", None)
            if stress is not None:
                row["mds_stress"] = float(stress)
        rows.append(row)
    return X, t, embeddings, pd.DataFrame(rows)


def fit_lda_iris():
    iris = load_iris()
    X, y = iris.data, iris.target
    pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2))
    Z = pipe.fit_transform(X, y)
    lda = pipe.named_steps["lineardiscriminantanalysis"]
    return iris, Z, lda


def save_figures(X, t, embeddings, metrics, iris, Z_lda):
    # 3D original Swiss roll
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    pts = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=9)
    ax.set_title("Original Swiss Roll (3D)")
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("x3")
    fig.colorbar(pts, ax=ax, shrink=0.65, label="Roll position t")
    fig.tight_layout(); fig.savefig(OUT / "01_original_swiss_roll.png", dpi=160); plt.close(fig)

    # Comparison panel: MDS, Isomap, t-SNE, LLE
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, name in zip(axes.ravel(), ["MDS", "Isomap", "t-SNE", "LLE"]):
        Z = embeddings[name]
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=t, cmap="viridis", s=9)
        metric = metrics.loc[metrics.method == name, "trustworthiness_at_10"].iloc[0]
        ax.set_title(f"{name} | trustworthiness@10={metric:.3f}")
        ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
    fig.suptitle("Swiss Roll: Different 2D Embeddings (same input)", fontsize=14)
    fig.subplots_adjust(top=0.91, hspace=0.28, wspace=0.25, right=0.88)
    cax = fig.add_axes([0.91, 0.18, 0.018, 0.62])
    fig.colorbar(sc, cax=cax, label="Original roll position t")
    fig.savefig(OUT / "02_swiss_roll_method_comparison.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # Isomap neighbor sensitivity comparison
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, k in zip(axes, [5, 10, 20]):
        model = Isomap(n_neighbors=k, n_components=2)
        Z = model.fit_transform(X)
        tw = trustworthiness(X, Z, n_neighbors=10)
        ax.scatter(Z[:, 0], Z[:, 1], c=t, cmap="viridis", s=8)
        ax.set_title(f"Isomap k={k}\ntrustworthiness@10={tw:.3f}")
        ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
    fig.suptitle("Isomap Sensitivity to n_neighbors")
    fig.tight_layout(); fig.savefig(OUT / "03_isomap_neighbor_sensitivity.png", dpi=160); plt.close(fig)

    # LDA projection on Iris dataset
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for cls, name, color in zip(range(3), iris.target_names, colors):
        mask = iris.target == cls
        ax.scatter(Z_lda[mask, 0], Z_lda[mask, 1], label=name, alpha=0.8, s=28, color=color)
    ax.set_title("LDA: Supervised 4D → 2D Projection (Iris)")
    ax.set_xlabel("Linear Discriminant 1"); ax.set_ylabel("Linear Discriminant 2")
    ax.legend(title="Class"); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(OUT / "04_lda_iris_projection.png", dpi=160); plt.close(fig)

    # Runtime + trustworthiness plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(metrics.method, metrics.fit_seconds)
    axes[0].set_ylabel("Fit time (seconds)"); axes[0].set_title("Runtime (this run only)")
    axes[1].bar(metrics.method, metrics.trustworthiness_at_10)
    axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("Trustworthiness @ 10")
    axes[1].set_title("Local-neighborhood preservation diagnostic")
    for ax in axes: ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(OUT / "05_runtime_and_trustworthiness.png", dpi=160); plt.close(fig)


def make_html(X, t, embeddings, metrics, Z_lda, iris):
    # Keep visualization fully offline; SVG points are generated from JSON in browser.
    payload = {
        "swiss": {
            name: {"xy": np.asarray(Z).round(6).tolist(), "color": np.asarray(t).round(6).tolist()}
            for name, Z in embeddings.items()
        },
        "metrics": metrics.replace({np.nan: None}).to_dict(orient="records"),
        "lda": {"xy": np.asarray(Z_lda).round(6).tolist(), "labels": iris.target.tolist(),
                "class_names": iris.target_names.tolist()}
    }
    payload_json = json.dumps(payload, separators=(",", ":"))
    html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lesson 8.7 — MDS, Isomap, t-SNE, LDA</title>
<style>
body{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#18202a}main{max-width:1050px;margin:28px auto;padding:0 18px}.card{background:white;border:1px solid #dce1e7;border-radius:14px;padding:18px;margin:16px 0}h1{margin-bottom:4px}p{line-height:1.55}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center}select{padding:9px 12px;border-radius:8px;border:1px solid #b8c0ca;background:white;font-size:15px}svg{width:100%;height:auto;max-height:620px;background:#fff;border:1px solid #e2e5ea;border-radius:10px}.small{color:#5d6875;font-size:13px}.metric{display:inline-block;padding:7px 10px;margin:4px;background:#f0f3f6;border-radius:8px;font-size:14px}button{padding:9px 13px;border:1px solid #b8c0ca;border-radius:8px;background:#fff;cursor:pointer}button.active{background:#243448;color:white}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #e5e8ed;text-align:left}
</style></head><body><main>
<h1>Lesson 8.7 — Other Dimensionality Reduction Techniques</h1>
<p>Explore precomputed scikit-learn embeddings on Swiss Roll. This offline lab visualizes results; it does not train models in the browser.</p>
<section class="card"><div class="controls"><label for="method"><b>Swiss Roll method:</b></label><select id="method"><option>MDS</option><option>Isomap</option><option>t-SNE</option><option>LLE</option></select><button id="ldaBtn">Show Iris LDA</button><button id="swissBtn" class="active">Show Swiss Roll</button></div>
<p id="description"></p><svg id="plot" viewBox="0 0 820 520" role="img" aria-label="Dimensionality reduction scatter plot"></svg><div id="metric"></div><p class="small">Swiss Roll point color represents the original roll-position parameter t. LDA point colors represent Iris classes.</p></section>
<section class="card"><h2>How the methods differ</h2><table><tr><th>Method</th><th>What it tries to preserve</th></tr><tr><td>MDS</td><td>Distances between instances</td></tr><tr><td>Isomap</td><td>Geodesic distances along a nearest-neighbor graph</td></tr><tr><td>t-SNE</td><td>Local similarity: similar points close, dissimilar points apart</td></tr><tr><td>LLE</td><td>Local linear reconstruction relationships</td></tr><tr><td>LDA</td><td>Class-discriminative directions (supervised)</td></tr></table></section>
<section class="card"><h2>Swiss Roll diagnostics</h2><div id="metrics"></div><p class="small">Trustworthiness@10 is a local-neighborhood diagnostic. It does not measure every method's intended objective equally, so use it alongside the visual structure and task requirements.</p></section>
</main>
<script>
const DATA = __DATA__;
const svg=document.getElementById('plot'), method=document.getElementById('method'); let view='swiss';
const ns='http://www.w3.org/2000/svg';
function el(tag,attrs={}){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);return e;}
function colorMap(v,min,max){let q=(v-min)/(max-min||1);let h=250-220*q;return `hsl(${h},68%,48%)`;}
function draw(){svg.innerHTML='';let points,desc,title,labels=null;
if(view==='swiss'){let item=DATA.swiss[method.value];points=item.xy;labels=item.color;desc={MDS:'MDS tries to preserve pairwise distances between instances.',Isomap:'Isomap builds a nearest-neighbor graph and tries to preserve graph geodesic distances.', 't-SNE':'t-SNE emphasizes keeping similar instances close and dissimilar instances apart; mainly useful for visualization.',LLE:'LLE preserves local linear relationships to nearest neighbors.'}[method.value];title=method.value+' — Swiss Roll';}
else{points=DATA.lda.xy;labels=DATA.lda.labels;desc='LDA is supervised: it uses class labels to learn discriminative projection axes. Iris has 3 classes, so at most 2 discriminant dimensions.';title='LDA — Iris';}
document.getElementById('description').textContent=desc;
const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);const pad=55,w=820,h=520;
svg.appendChild(el('text',{x:w/2,y:26,'text-anchor':'middle','font-size':18,fill:'#253244'})).textContent=title;
svg.appendChild(el('line',{x1:pad,y1:h-pad,x2:w-pad,y2:h-pad,stroke:'#788391'}));svg.appendChild(el('line',{x1:pad,y1:pad,x2:pad,y2:h-pad,stroke:'#788391'}));
const lmin=Math.min(...labels),lmax=Math.max(...labels);
points.forEach((p,i)=>{let cx=pad+(p[0]-xmin)/(xmax-xmin||1)*(w-2*pad),cy=h-pad-(p[1]-ymin)/(ymax-ymin||1)*(h-2*pad);let c=view==='swiss'?colorMap(labels[i],lmin,lmax):['#3478bf','#e28b2c','#369b72'][labels[i]];svg.appendChild(el('circle',{cx,cy,r:view==='swiss'?3.4:4.3,fill:c,opacity:.82}));});
svg.appendChild(el('text',{x:w/2,y:h-9,'text-anchor':'middle','font-size':12,fill:'#536171'})).textContent='Embedding dimension 1';
svg.appendChild(el('text',{x:18,y:h/2,transform:`rotate(-90 18 ${h/2})`,'text-anchor':'middle','font-size':12,fill:'#536171'})).textContent='Embedding dimension 2';
if(view==='swiss'){const r=DATA.metrics.find(x=>x.method===method.value);document.getElementById('metric').innerHTML=`<span class="metric">Trustworthiness@10: ${r.trustworthiness_at_10.toFixed(4)}</span><span class="metric">Fit time: ${r.fit_seconds.toFixed(3)} s (measured run)</span>`;}else{document.getElementById('metric').innerHTML='<span class="metric">Input: 4 features</span><span class="metric">Output: 2 discriminant components</span>';}
}
method.addEventListener('change',()=>{view='swiss';draw();});document.getElementById('ldaBtn').onclick=()=>{view='lda';draw();document.getElementById('ldaBtn').classList.add('active');document.getElementById('swissBtn').classList.remove('active');};document.getElementById('swissBtn').onclick=()=>{view='swiss';draw();document.getElementById('swissBtn').classList.add('active');document.getElementById('ldaBtn').classList.remove('active');};
document.getElementById('metrics').innerHTML='<table><tr><th>Method</th><th>Trustworthiness@10</th><th>Fit time (s)</th></tr>'+DATA.metrics.map(r=>`<tr><td>${r.method}</td><td>${r.trustworthiness_at_10.toFixed(4)}</td><td>${r.fit_seconds.toFixed(3)}</td></tr>`).join('')+'</table>';draw();
</script></body></html>'''.replace("__DATA__", payload_json)
    (HERE / "interactive_lesson_8_7.html").write_text(html, encoding="utf-8")


def build_notebook():
    import nbformat as nbf
    nb = nbf.v4.new_notebook()
    cells = []
    cells.append(nbf.v4.new_markdown_cell("""# Lesson 8.7 — MDS, Isomap, t-SNE & LDA

**Song ngữ English–Vietnamese.** Bài này bám theo mục *Other Dimensionality Reduction Techniques* trong Chapter 8. Chúng ta sẽ so sánh MDS, Isomap, t-SNE trên Swiss Roll, sau đó dùng LDA có nhãn trên Iris.

**Learning objectives**
- Explain what each method tries to preserve.
- Compare global-distance and local-neighborhood approaches.
- Understand why LDA is supervised and differs from the manifold methods.
- Visualize embeddings and inspect a local-neighborhood diagnostic.

This notebook uses built-in scikit-learn datasets and runs offline."""))
    cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_swiss_roll, load_iris
from sklearn.manifold import MDS, Isomap, TSNE, LocallyLinearEmbedding, trustworthiness
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
OUT = Path('outputs')
OUT.mkdir(exist_ok=True)"""))
    cells.append(nbf.v4.new_markdown_cell("""## 1. Generate Swiss Roll

The original data lives in 3D but has an underlying 2D rolled surface. We color points using the generating parameter `t` to see how each method unfolds (or rearranges) the roll.

**English:** Swiss Roll is a useful toy example for comparing manifold-learning methods.

**Tiếng Việt:** Swiss Roll là dữ liệu mô phỏng giúp quan sát cách các thuật toán thể hiện cấu trúc phi tuyến."""))
    cells.append(nbf.v4.new_code_cell("""X_swiss, t = make_swiss_roll(n_samples=500, noise=0.2, random_state=RANDOM_STATE)
print('Original shape:', X_swiss.shape)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(X_swiss[:, 0], X_swiss[:, 1], X_swiss[:, 2], c=t, cmap='viridis', s=9)
ax.set_title('Original Swiss Roll (3D)')
ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('x3')
fig.colorbar(sc, ax=ax, label='Roll position t')
plt.show()"""))
    cells.append(nbf.v4.new_markdown_cell("""## 2. MDS — preserve pairwise distances

MDS (Multidimensional Scaling) reduces dimensions while trying to preserve distances between instances.


a) It focuses on pairwise distances in the original feature space.

b) For a curved manifold, straight-line Euclidean distance may differ from distance traveled along the surface.

`sklearn.manifold.MDS`"""))
    cells.append(nbf.v4.new_code_cell("""mds = MDS(n_components=2, metric=True, n_init=1, max_iter=100,
          normalized_stress='auto', random_state=RANDOM_STATE, init='random')
t0 = time.perf_counter()
Z_mds = mds.fit_transform(X_swiss)
mds_time = time.perf_counter() - t0
print('MDS shape:', Z_mds.shape, '| fit seconds:', round(mds_time, 3))"""))
    cells.append(nbf.v4.new_markdown_cell("""## 3. Isomap — preserve geodesic distances

Isomap creates a graph by connecting each sample to its nearest neighbors. It then tries to preserve **geodesic distances** along this graph.

**Geodesic distance:** a distance measured along a surface/graph rather than straight through ambient space. The book describes it as a shortest-path distance in the neighbor graph."""))
    cells.append(nbf.v4.new_code_cell("""isomap = Isomap(n_neighbors=10, n_components=2)
t0 = time.perf_counter()
Z_isomap = isomap.fit_transform(X_swiss)
isomap_time = time.perf_counter() - t0
print('Isomap shape:', Z_isomap.shape, '| fit seconds:', round(isomap_time, 3))"""))
    cells.append(nbf.v4.new_markdown_cell("""## 4. t-SNE — preserve local similarities for visualization

t-SNE tries to keep similar instances close and dissimilar instances apart. It is mostly used for visualization, such as plotting clusters in high-dimensional data.

**Important:** do not read t-SNE axes as original features or treat global distances between separated clusters as quantitatively meaningful."""))
    cells.append(nbf.v4.new_code_cell("""tsne = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto',
            max_iter=1000, random_state=RANDOM_STATE)
t0 = time.perf_counter()
Z_tsne = tsne.fit_transform(X_swiss)
tsne_time = time.perf_counter() - t0
print('t-SNE shape:', Z_tsne.shape, '| fit seconds:', round(tsne_time, 3))"""))
    cells.append(nbf.v4.new_markdown_cell("""## 5. LLE — preserve local linear reconstruction relationships

LLE (covered in Lesson 8.6) models each point using its nearest neighbors and tries to keep these local relationships in the lower-dimensional embedding. We include it as a reference in the comparison."""))
    cells.append(nbf.v4.new_code_cell("""lle = LocallyLinearEmbedding(n_neighbors=10, n_components=2, method='standard', random_state=RANDOM_STATE)
t0 = time.perf_counter()
Z_lle = lle.fit_transform(X_swiss)
lle_time = time.perf_counter() - t0
print('LLE shape:', Z_lle.shape, '| fit seconds:', round(lle_time, 3))"""))
    cells.append(nbf.v4.new_markdown_cell("""## 6. Compare embeddings

Each panel is colored by the original Swiss Roll parameter `t`. The visual appearance reflects the method's objective, not a single universal quality score."""))
    cells.append(nbf.v4.new_code_cell("""embeddings = {'MDS': Z_mds, 'Isomap': Z_isomap, 't-SNE': Z_tsne, 'LLE': Z_lle}
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, (name, Z) in zip(axes.ravel(), embeddings.items()):
    tw = trustworthiness(X_swiss, Z, n_neighbors=10)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=t, cmap='viridis', s=9)
    ax.set_title(f'{name} | trustworthiness@10={tw:.3f}')
    ax.set_xlabel('Component 1'); ax.set_ylabel('Component 2')
fig.colorbar(sc, ax=axes.ravel().tolist(), label='Original roll position t', shrink=0.8)
plt.show()"""))
    cells.append(nbf.v4.new_markdown_cell("""## 7. LDA — a supervised dimensionality reduction method

LDA differs from MDS, Isomap, t-SNE, and LLE: it uses class labels and learns discriminative axes. In the book, LDA is described as a linear classification algorithm whose axes can also be used to project data before another classifier.

For `c` classes, LDA can provide at most `c - 1` discriminant dimensions (and cannot exceed the number of input features). Here Iris has 3 classes, so 2 dimensions are possible."""))
    cells.append(nbf.v4.new_code_cell("""iris = load_iris()
X_iris, y_iris = iris.data, iris.target
lda_pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2))
Z_lda = lda_pipe.fit_transform(X_iris, y_iris)
lda = lda_pipe.named_steps['lineardiscriminantanalysis']
print('Iris original:', X_iris.shape, '| LDA reduced:', Z_lda.shape)
print('LDA explained variance ratio:', lda.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(8, 6))
for cls, name in enumerate(iris.target_names):
    mask = y_iris == cls
    ax.scatter(Z_lda[mask, 0], Z_lda[mask, 1], label=name, alpha=0.8, s=28)
ax.set_title('LDA: Iris 4D → 2D (supervised)')
ax.set_xlabel('Linear Discriminant 1'); ax.set_ylabel('Linear Discriminant 2')
ax.legend(); ax.grid(alpha=0.2); plt.show()"""))
    cells.append(nbf.v4.new_markdown_cell("""## 8. Diagnostic comparison

Trustworthiness measures whether neighbors in the embedding were also neighbors in the original space. It is a useful local-structure diagnostic, but it does not evaluate all methods' intended objectives equally (for example, MDS emphasizes pairwise distances). Runtime depends on data size, hardware, solver choices, and library versions."""))
    cells.append(nbf.v4.new_code_cell("""rows = []
for name, Z, elapsed in [
    ('MDS', Z_mds, mds_time), ('Isomap', Z_isomap, isomap_time),
    ('t-SNE', Z_tsne, tsne_time), ('LLE', Z_lle, lle_time)
]:
    rows.append({'method': name, 'fit_seconds': elapsed,
                 'trustworthiness_at_10': trustworthiness(X_swiss, Z, n_neighbors=10)})
metrics = pd.DataFrame(rows).sort_values('method')
metrics"""))
    cells.append(nbf.v4.new_markdown_cell("""## 9. Summary

| Technique | Main structure it tries to preserve | Supervised? |
|---|---|---|
| MDS | Pairwise distances | No |
| Isomap | Geodesic distances on a neighbor graph | No |
| t-SNE | Local similarities | No |
| LLE | Local linear reconstruction relationships | No |
| LDA | Class-discriminative directions | Yes |

**Practical selection:** choose based on the structure and downstream task you need to preserve. For visualization, t-SNE can be useful; for geodesic structure, try Isomap; for class-aware projection, consider LDA. Always inspect the resulting embedding and evaluate it for your task."""))
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}}
    path = HERE / "lesson_8_7_mds_isomap_tsne_lda.ipynb"
    nbf.write(nb, path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=500)
    args = parser.parse_args()
    X, t, embeddings, metrics = fit_swiss_roll_methods(args.samples)
    iris, Z_lda, lda = fit_lda_iris()
    save_figures(X, t, embeddings, metrics, iris, Z_lda)
    metrics.to_csv(OUT / "lesson_8_7_metrics.csv", index=False)
    solutions = {
        "book_topics": ["MDS", "Isomap", "t-SNE", "LDA"],
        "swiss_roll_samples": args.samples,
        "swiss_roll_features": 3,
        "embedding_features": 2,
        "metrics": metrics.replace({np.nan: None}).to_dict(orient="records"),
        "iris_lda": {"input_shape": list(iris.data.shape), "output_shape": list(Z_lda.shape),
                     "n_classes": int(len(np.unique(iris.target))),
                     "max_discriminant_dimensions": int(min(iris.data.shape[1], len(np.unique(iris.target))-1)),
                     "explained_variance_ratio": lda.explained_variance_ratio_.tolist()},
        "notes": ["MDS aims to preserve pairwise distances.",
                  "Isomap aims to preserve graph geodesic distances.",
                  "t-SNE emphasizes local similarities and is mainly used for visualization.",
                  "LDA is supervised and learns class-discriminative axes.",
                  "Trustworthiness is a local-neighborhood diagnostic, not a universal score."]
    }
    (HERE / "lesson_8_7_solutions.json").write_text(json.dumps(solutions, indent=2), encoding="utf-8")
    make_html(X, t, embeddings, metrics, Z_lda, iris)
    print("\nSwiss Roll embeddings:")
    print(metrics.to_string(index=False))
    print("\nIris LDA:", X_iris_shape := iris.data.shape, "->", Z_lda.shape)
    print("LDA variance ratio:", np.round(lda.explained_variance_ratio_, 4))
    print("Outputs saved to", OUT)
    print("scikit-learn", sklearn.__version__)

if __name__ == "__main__":
    main()
