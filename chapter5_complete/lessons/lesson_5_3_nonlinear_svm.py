"""Lesson 5.3: Nonlinear SVM classification and kernel trick.

Problem First: Vì sao cần kernel trick cho dữ liệu không tuyến tính?
---------------------------------------------------------------------
Dataset moons (600 mẫu, noise=0.25) không tách được bằng đường thẳng: linear
SVC chỉ đạt ~86.7% test accuracy (nguồn: CHAPTER5_RESULTS.md §Lesson 5.3).
SVM tuyến tính tìm hyperplane trực tiếp trong không gian gốc, nên biên quyết
định bị bó buộc là thẳng — nó không đủ biểu mô cho ranh giới cong.

Kernel trick giải quyết bằng cách ánh xạ ngầm x → φ(x) vào không gian chiều
cao hơn rồi học hyperplane tuyến tính ở đó, nhưng chỉ cần điểm sản phẩm
K(x, z) = φ(x)·φ(z) — không bao giờ tính φ(x) thực sự (điểm mấu chốt:
chi phí chỉ phụ thuộc số mẫu, không phụ thuộc chiều φ):
  - polynomial kernel: K = (γ·x·z + r)^d — biên cong bậc d
  - RBF kernel:       K = exp(-γ·‖x−z‖²) — biên "tổ ong"; γ lớn → phức tạp cao
Bài học so sánh 6 cách nonlinearize: kernel ngầm (poly, RBF) vs feature
engineering tường minh (PolynomialFeatures, RBF similarity landmarks) và
đo tiếp gamma sensitivity với C cố định.

Expected output (kết quả đã có trong outputs/, xác minh trong
CHAPTER5_RESULTS.md §Lesson 5.3 — không phải số bịa tay):
  outputs/nonlinear_kernel_comparison.csv — 6 dòng, cột
  model / train_accuracy / test_accuracy / support_vectors:
    linear                     train 0.8644  test 0.8667  SV 152
    polynomial degree 3        train 0.9356  test 0.9333  SV  93
    RBF C=1 gamma=0.1          train 0.8800  test 0.8733  SV 163
    RBF C=10 gamma=1           train 0.9489  test 0.9467  SV  82
    explicit polynomial features train 0.9133 test 0.9267 SV 106
    RBF similarity features    train 0.9444  test 0.9467  SV  96
  outputs/rbf_gamma_sensitivity.csv — gamma 0.01/0.1/1/10 →
  test 0.8533 / 0.8733 / 0.9333 / 0.9467 (SV 218/163/107/206)
  PNG: outputs/04_nonlinear_kernel_boundaries.png,
       outputs/05_rbf_gamma_sensitivity.png
Shape-check: assert X.ndim == 2 (shape (600, 2)) ngay sau make_moons.
"""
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
    assert X.ndim == 2 and X.shape == (600, 2)  # shape-check: (n_samples, n_features) = (600, 2)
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
    # Expected output (nguồn: outputs/nonlinear_kernel_comparison.csv, CHAPTER5_RESULTS.md §5.3):
    #   linear 0.8667 test / poly3 0.9333 / RBF(0.1) 0.8733 / RBF(1) 0.9467 /
    #   explicit poly 0.9267 / RBF similarity 0.9467 (test accuracy, seed 42)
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
    # Expected output (nguồn: outputs/rbf_gamma_sensitivity.csv): gamma 0.01/0.1/1/10
    #   → test 0.8533 / 0.8733 / 0.9333 / 0.9467 (SV 218/163/107/206, seed 42)
    print("Saved nonlinear kernel comparison and gamma sensitivity")
    # Expected output: dòng "Saved nonlinear kernel comparison and gamma sensitivity"
    #   + 2 CSV (nonlinear_kernel_comparison.csv, rbf_gamma_sensitivity.csv)
    #   + 2 PNG (04_nonlinear_kernel_boundaries.png, 05_rbf_gamma_sensitivity.png) trong outputs/

if __name__ == "__main__":
    main()
