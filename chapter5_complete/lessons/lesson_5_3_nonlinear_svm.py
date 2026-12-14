"""Lesson 5.3: nonlinear SVM classification and kernel trick."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir, savefig, plot_decision_boundary

class RBFSimilarityFeatures(BaseEstimator, TransformerMixin):
    """Map each sample to RBF similarities with training samples (landmarks)."""
    def __init__(self, gamma=1.0):
        self.gamma = gamma
    def fit(self, X, y=None):
        self.landmarks_ = np.asarray(X)
        return self
    def transform(self, X):
        return rbf_kernel(np.asarray(X), self.landmarks_, gamma=self.gamma)

def main():
    X,y=make_moons(n_samples=600, noise=0.25, random_state=42)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    models={
      "linear": make_pipeline(StandardScaler(), SVC(kernel="linear", C=1)),
      "polynomial degree 3": make_pipeline(StandardScaler(), SVC(kernel="poly", degree=3, coef0=1, C=5)),
      "RBF C=1 gamma=0.1": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma=0.1)),
      "RBF C=10 gamma=1": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma=1)),
      "explicit polynomial features": make_pipeline(StandardScaler(), PolynomialFeatures(degree=3, include_bias=False),
                                                      StandardScaler(), SVC(kernel="linear", C=1)),
      "RBF similarity features": make_pipeline(StandardScaler(), RBFSimilarityFeatures(gamma=5),
                                                SVC(kernel="linear", C=1)),
    }
    rows=[]
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    for (name,model),ax in zip(models.items(),axes.ravel()):
        model.fit(X_train,y_train)
        tr=accuracy_score(y_train,model.predict(X_train)); te=accuracy_score(y_test,model.predict(X_test))
        rows.append({"model":name,"train_accuracy":tr,"test_accuracy":te,"support_vectors":len(model[-1].support_)})
        plot_decision_boundary(ax,model,X_train,y_train,name)
    savefig(fig,"04_nonlinear_kernel_boundaries.png")
    df=pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv(output_dir()/"nonlinear_kernel_comparison.csv",index=False)
    # Gamma sensitivity with a fixed C.
    gammas=[0.01,0.1,1,10]
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    for gamma,ax in zip(gammas,axes.ravel()):
        model=make_pipeline(StandardScaler(),SVC(kernel="rbf",C=1,gamma=gamma)).fit(X_train,y_train)
        rows.append({"gamma":gamma,"train_accuracy":accuracy_score(y_train,model.predict(X_train)),
                     "test_accuracy":accuracy_score(y_test,model.predict(X_test)),"support_vectors":len(model[-1].support_)})
        plot_decision_boundary(ax,model,X_train,y_train,f"RBF gamma={gamma}")
    savefig(fig,"05_rbf_gamma_sensitivity.png")
    pd.DataFrame(rows).to_csv(output_dir()/"rbf_gamma_sensitivity.csv",index=False)
    print("Saved nonlinear kernel comparison and gamma sensitivity")

if __name__ == "__main__":
    main()
