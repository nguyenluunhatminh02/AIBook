"""Lesson 5.5: Under the Hood — Solving the Soft-Margin Linear SVM Dual Problem.

Problem First: Why solve the dual?
-----------------------------------
The primal SVM problem minimizes 0.5||w||² + C·Σξᵢ subject to yᵢ(w·xᵢ+b) ≥ 1-ξᵢ.
This is a convex QP in (w,b,ξ) with n+d+1 variables. The dual reformulation:
  max  Σαᵢ - 0.5·ΣᵢΣⱼ αᵢαⱼyᵢyⱼ(xᵢ·xⱼ)
  s.t. Σαᵢyᵢ = 0,  0 ≤ αᵢ ≤ C
has exactly n variables (one per sample), and the kernel trick emerges naturally.
More importantly, the dual reveals WHAT the SVM learns: each αᵢ measures how much
sample i "pushes" the decision boundary. Only support vectors (αᵢ > 0) matter at
prediction time — this is the sparsity that makes SVMs efficient.

What we verify in this lesson:
  1. Strong duality: dual objective ≈ primal objective (gap ≈ 0)
  2. Recovery: w = Σαᵢyᵢxᵢ matches sklearn's coef_
  3. Bias b: recovered from free support vectors (0 < αᵢ < C) via KKT conditions
  4. Sparsity: only a subset of αᵢ are nonzero → support vectors

Math Intuition (3-tier):
  Level 1 — αᵢ = "importance score": how much sample i matters for the boundary.
            αᵢ = 0 → sample is safely inside its margin, ignored at prediction.
            0 < αᵢ < C → sample lies exactly on the margin (free SV), determines b.
            αᵢ = C → sample violates the margin (bounded SV), inside or wrong side.
  Level 2 — Notation: Qᵢⱼ = yᵢyⱼ(xᵢ·xⱼ) is the Hessian; 1ᵀα is the linear term.
            The constraint yᵀα = 0 enforces that positive and negative classes
            exert equal total "push" — the boundary is balanced.
  Level 3 — Derivation sketch (ESSENTIAL): Lagrangian of primal → stationarity
            w = Σαᵢyᵢxᵢ, substitute back → dual. KKT complementary slackness:
            αᵢ(1 - ξᵢ - yᵢf(xᵢ)) = 0 and μᵢξᵢ = 0 where μᵢ = C - αᵢ.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import make_blobs
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir, savefig

def solve_linear_svm_dual(X, y, C=1.0):
    """Solve the soft-margin linear SVM dual: min 0.5·αᵀQα − 1ᵀα, s.t. yᵀα=0, 0≤α≤C.

    Mechanism:
      - Qᵢⱼ = yᵢyⱼ(xᵢ·xⱼ) is the Gram matrix weighted by labels.
      - The linear term −1ᵀα encourages α to grow (larger margin).
      - The quadratic term 0.5·αᵀQα penalizes correlated α's (prevents overfitting).
      - Equality constraint yᵀα = 0: balance between positive and negative classes.
      - Box constraints 0 ≤ αᵢ ≤ C: control sparsity and margin violations.

    Returns:
      alpha: dual variables (n,) — importance of each sample.
      w: primal weight vector recovered via w = Σαᵢyᵢxᵢ.
      b: bias recovered from free support vectors (KKT condition).
      result: scipy OptimizeResult with solver diagnostics.
    """
    y=np.asarray(y,dtype=float)
    K=X@X.T
    Q=np.outer(y,y)*K
    n=len(y)
    def objective(a): return 0.5*a@Q@a - np.sum(a)
    def gradient(a): return Q@a - np.ones(n)
    constraints=[{"type":"eq","fun":lambda a: np.dot(a,y),"jac":lambda a:y}]
    result=minimize(objective,np.zeros(n),jac=gradient,bounds=[(0,C)]*n,
                    constraints=constraints,method="SLSQP",
                    options={"ftol":1e-12,"maxiter":5000})
    if not result.success:
        raise RuntimeError(f"Dual optimization failed: {result.message}")
    alpha=result.x
    # Recover primal w from dual: w = Σᵢ αᵢyᵢxᵢ (stationarity condition)
    w=((alpha*y)[:,None]*X).sum(axis=0)
    support=alpha>1e-6
    # Free support vectors: 0 < αᵢ < C → lie exactly on margin → determine b via KKT
    free=(alpha>1e-6)&(alpha<C-1e-6)
    candidates=free if np.any(free) else support
    b=float(np.median(y[candidates]-X[candidates]@w))
    return alpha,w,b,result

def main():
    X,y0=make_blobs(n_samples=60,centers=[(-1.5,0),(1.5,0)],cluster_std=.45,random_state=42)
    y=np.where(y0==0,-1,1)
    # Input validation: X must be 2D, y must match number of samples
    assert X.ndim == 2 and len(y) == len(X), f"Shape mismatch: X{X.shape}, y{y.shape}"
    C=1.0
    alpha,w,b,result=solve_linear_svm_dual(X,y,C)
    dual_obj=-result.fun
    margin=np.maximum(0,1-y*(X@w+b)).sum()
    primal_obj=.5*np.dot(w,w)+C*margin
    sklearn_svc=SVC(kernel="linear",C=C).fit(X,y)
    w_s=sklearn_svc.coef_[0]; b_s=sklearn_svc.intercept_[0]
    rows=[{"quantity":"dual objective","value":dual_obj},
          {"quantity":"primal objective reconstructed","value":primal_obj},
          {"quantity":"objective gap","value":abs(primal_obj-dual_obj)},
          {"quantity":"||w_dual - w_sklearn||","value":np.linalg.norm(w-w_s)},
          {"quantity":"|b_dual - b_sklearn|","value":abs(b-b_s)},
          {"quantity":"support vectors (dual alpha > 1e-6)","value":int(np.sum(alpha>1e-6))},
          {"quantity":"training accuracy","value":accuracy_score(y,np.where(X@w+b>=0,1,-1))}]
    df=pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv(output_dir()/"dual_primal_validation.csv",index=False)
    alphas=pd.DataFrame({"sample_index":np.arange(len(y)),"label":y,"alpha":alpha,"is_support_vector":alpha>1e-6})
    alphas.to_csv(output_dir()/"dual_alpha_coefficients.csv",index=False)

    # =========================================================================
    # VISUAL INTUITION: What does the dual solution look like?
    # =========================================================================
    # The figure below shows:
    #   - Black solid line: decision boundary w·x + b = 0 (recovered from dual α)
    #   - Black dashed lines: margin boundaries w·x + b = ±1
    #   - Red circles: support vectors (αᵢ > 0) — the ONLY points that matter
    #   - Blue/orange dots: all other points — their αᵢ = 0, completely ignored
    #
    # ASCII schematic of what we see:
    #        Class -1          |          Class +1
    #              o           |           o
    #         o       o   SV   |   SV   o       o
    #              o    -------|-------    o
    #                   margin | margin
    #   The margin width = 2/||w||. Support vectors touch the margin lines.
    #   Points far from the boundary have αᵢ = 0 and don't constrain the solution.
    # =========================================================================

    fig,ax=plt.subplots(figsize=(8,6)); ax.scatter(X[y==-1,0],X[y==-1,1],label="-1",alpha=.8); ax.scatter(X[y==1,0],X[y==1,1],label="+1",alpha=.8)
    sv=alpha>1e-6; ax.scatter(X[sv,0],X[sv,1],s=150,facecolors="none",edgecolors="red",linewidths=1.8,label="Support vectors")
    xx=np.linspace(X[:,0].min()-.5,X[:,0].max()+.5,200)
    if abs(w[1])>1e-10:
        ax.plot(xx,-(w[0]*xx+b)/w[1],"k-",label="Dual decision boundary")
        ax.plot(xx,-(w[0]*xx+b-1)/w[1],"k--",alpha=.6)
        ax.plot(xx,-(w[0]*xx+b+1)/w[1],"k--",alpha=.6)
    ax.set_title("Linear SVM from dual optimization"); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend(); savefig(fig,"08_dual_svm_support_vectors.png")
    print("Optimization success:",result.success)

    # =========================================================================
    # ENGINEERING APPLICATION: Solver choices and production checks
    # =========================================================================
    # In production, you rarely solve the dual by hand with SLSQP. Instead:
    #   - liblinear (sklearn's LinearSVC): coordinate descent on primal, O(n·d),
    #     preferred for large-scale linear SVM (n > 10k, d > 1k).
    #   - SMO (sklearn's SVC with kernel): sequential minimal optimization on dual,
    #     O(n²·d) to O(n³·d), required for kernel trick (nonlinear SVM).
    #   - Our SLSQP demo: educational — shows the dual structure, not production-ready.
    #
    # Production diagnostic: KKT residual check
    #   For each sample i, compute: rᵢ = αᵢ · (yᵢf(xᵢ) - 1 + ξᵢ)
    #   where f(x) = w·x + b and ξᵢ = max(0, 1 - yᵢf(xᵢ)).
    #   KKT requires rᵢ ≈ 0 for all i. Large residuals indicate solver failure
    #   or numerical issues (common with ill-conditioned Q or tight tolerances).
    #
    # Hyperparameter C: controls the trade-off
    #   - Small C (e.g., 0.01): wide margin, more margin violations, softer boundary.
    #     Expected: fewer support vectors (αᵢ = C dominates), lower training accuracy.
    #   - Large C (e.g., 100): narrow margin, fewer violations, harder boundary.
    #     Expected: more support vectors (0 < αᵢ < C), higher training accuracy.
    #   Debug task: set C=0.01 and predict the number of support vectors BEFORE
    #     running. Then check dual_alpha_coefficients.csv — how close were you?
    # =========================================================================

if __name__ == "__main__":
    main()
