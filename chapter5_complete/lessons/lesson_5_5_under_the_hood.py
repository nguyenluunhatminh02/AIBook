"""Lesson 5.5: solve the soft-margin linear SVM dual problem."""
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
    """Solve min 1/2 a'Qa - 1'a, s.t. y'a=0 and 0<=a<=C."""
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
    w=((alpha*y)[:,None]*X).sum(axis=0)
    support=alpha>1e-6
    free=(alpha>1e-6)&(alpha<C-1e-6)
    candidates=free if np.any(free) else support
    b=float(np.median(y[candidates]-X[candidates]@w))
    return alpha,w,b,result

def main():
    X,y0=make_blobs(n_samples=60,centers=[(-1.5,0),(1.5,0)],cluster_std=.45,random_state=42)
    y=np.where(y0==0,-1,1)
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
    fig,ax=plt.subplots(figsize=(8,6)); ax.scatter(X[y==-1,0],X[y==-1,1],label="-1",alpha=.8); ax.scatter(X[y==1,0],X[y==1,1],label="+1",alpha=.8)
    sv=alpha>1e-6; ax.scatter(X[sv,0],X[sv,1],s=150,facecolors="none",edgecolors="red",linewidths=1.8,label="Support vectors")
    xx=np.linspace(X[:,0].min()-.5,X[:,0].max()+.5,200)
    if abs(w[1])>1e-10:
        ax.plot(xx,-(w[0]*xx+b)/w[1],"k-",label="Dual decision boundary")
        ax.plot(xx,-(w[0]*xx+b-1)/w[1],"k--",alpha=.6)
        ax.plot(xx,-(w[0]*xx+b+1)/w[1],"k--",alpha=.6)
    ax.set_title("Linear SVM from dual optimization"); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend(); savefig(fig,"08_dual_svm_support_vectors.png")
    print("Optimization success:",result.success)

if __name__ == "__main__":
    main()
