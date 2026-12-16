"""Lesson 5.4: linear and nonlinear Support Vector Regression.

Problem First — Bài toán:
    Cho dữ liệu hồi quy (x_i, y_i), tìm hàm f(x) = w·x + b (hoặc bản đồ kernel)
    sao cho sai số dự đoán nằm trong dải ±ε thường KHÔNG bị phạt — đó là
    epsilon-insensitive loss::

        L_eps(y, f(x)) = max(0, |y - f(x)| - ε)

    Song song đó vẫn giữ hàm mượt (regularization ||w||²), nên bài toán SVR là::

        min  0.5·||w||² + C · Σ_i max(0, |y_i − f(x_i)| − ε)

    - ε nhỏ  → bám sát dữ liệu (nhiều support vector, dễ overfit).
    - ε lớn  → "tha thứ" sai số trong tube, ít SV hơn, mô hình phẳng hơn.
    - C lớn  → phạt nặng điểm nằm ngoài tube (fit chặt); C nhỏ → coi nhẹ outlier.
    - Kernel (poly/RBF) cho phép fit hàm cong như đoạn quadratic ở phần 2.

Đoạn này chạy offline (sklearn + matplotlib), in bảng metrics và lưu
figure vào ``outputs/``. Kết quả thực tế xem comment ``# Expected:`` cạnh
``print`` ở cuối ``main()``.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVR, SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir, savefig

def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train,y_train); pred=model.predict(X_test)
    return {"model":name,"test_mae":mean_absolute_error(y_test,pred),
            "test_rmse":mean_squared_error(y_test,pred)**0.5,
            "n_support_vectors":int(len(model[-1].support_)) if hasattr(model[-1],"support_") else np.nan}

def main():
    rng=np.random.default_rng(42)
    X=np.linspace(-3,3,500).reshape(-1,1)
    y=2+1.6*X[:,0]+rng.normal(0,.6,len(X))
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=42)
    # ### Visual: epsilon-tube — sơ đồ minh họa epsilon-insensitive loss
    #
    #   y ^
    #     |                  o        o
    #     |          .......'o........o.......'....  f(x) + ε   (rãnh trên)
    #     |         :       :                 :
    #     |         :   zone ε-insensitive    :   ← |y − f(x)| ≤ ε
    #     |         :       :   loss = 0      :      (không bị phạt)
    #     |  -------:-------:-----------------:----  f(x)   (hyperplane)
    #     |         :       :                 :
    #     |          '.......'.................'...   f(x) − ε   (rãnh dưới)
    #     |      o        o        o      o
    #     +-----------------------------------------> x
    #        điểm ngoài tube → slack ξ > 0, phạt bởi C·ξ
    #        điểm trong tube → ξ = 0, contribution vào loss = 0
    #
    linear=make_pipeline(StandardScaler(),LinearSVR(C=1,epsilon=.5,random_state=42,max_iter=30000))
    linear.fit(X_train,y_train)
    rows=[evaluate("LinearSVR C=1 epsilon=0.5",linear,X_train,X_test,y_train,y_test)]
    xline=np.linspace(X.min(),X.max(),300).reshape(-1,1)
    fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(X_train,y_train,s=16,alpha=.45,label="Train")
    ax.plot(xline,linear.predict(xline),color="black",label="LinearSVR")
    # Approximate epsilon tube on original target scale because X is standardized internally.
    # Expected: điểm dữ liệu trong dải f(x)±0.5 → epsilon-insensitive loss = 0;
    #           ngoài dải → loss = |y − f(x)| − 0.5 (thể hiện bằng vùng tô màu).
    ax.fill_between(xline[:,0],linear.predict(xline)-.5,linear.predict(xline)+.5,alpha=.2,label="epsilon tube (±0.5)")
    ax.set_title("Linear Support Vector Regression"); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(); savefig(fig,"06_linear_svr.png")

    Xq=np.linspace(-3,3,600).reshape(-1,1)
    yq=.2+.1*Xq[:,0]+.5*Xq[:,0]**2+rng.normal(0,.2,len(Xq))
    Xtr,Xte,ytr,yte=train_test_split(Xq,yq,test_size=.25,random_state=42)
    configs=[("C=0.01",.01), ("C=0.1",.1), ("C=10",10)]
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for (name,C),ax in zip(configs,axes):
        model=make_pipeline(StandardScaler(),SVR(kernel="poly",degree=2,C=C,epsilon=.1))
        row=evaluate(f"Polynomial SVR {name}",model,Xtr,Xte,ytr,yte); rows.append(row)
        model.fit(Xtr,ytr); ax.scatter(Xtr,ytr,s=12,alpha=.3); ax.plot(Xq,model.predict(Xq),color="black")
        ax.set_title(name); ax.set_xlabel("x"); ax.set_ylabel("y")
    savefig(fig,"07_polynomial_svr_regularization.png")
    df=pd.DataFrame(rows)
    # Expected (đã chạy thật, seed=42, sklearn trên máy này) — in ra bảng metrics:
    #                     model  test_mae  test_rmse  n_support_vectors
    #   LinearSVR C=1 epsilon=0.5  0.465134   0.569277                NaN
    #       Polynomial SVR C=0.01  0.321531   0.407811              327.0
    #        Polynomial SVR C=0.1  0.286472   0.342669              335.0
    #        Polynomial SVR C=10  0.282931   0.335374              338.0
    #   (LinearSVR không có thuộc tính support_ → NaN; với poly SVR, C càng lớn
    #    thì fit càng chặt → MAE/RMSE giảm, số support vector tăng.)
    # Kèm theo: outputs/06_linear_svr.png, outputs/07_polynomial_svr_regularization.png,
    #           outputs/svm_regression_metrics.csv
    print(df.to_string(index=False)); df.to_csv(output_dir()/"svm_regression_metrics.csv",index=False)

if __name__ == "__main__":
    main()
