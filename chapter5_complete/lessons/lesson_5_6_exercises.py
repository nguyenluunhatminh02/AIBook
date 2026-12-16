"""Lesson 5.6: Chapter 5 exercises 9, 10, and optional 11.

================================================================================
STAGE 1 — PROBLEM FIRST
================================================================================
Đề bài (move từ EXERCISE_SOLUTIONS.md, ấn phẩm 3rd edition):

  - Ex 9  — Compare linear classifiers: train LinearSVC, SVC(kernel="linear")
    and SGDClassifier(loss="hinge") on the same linearly separable data.
    Their solutions should be broadly similar, not numerically identical.
  - Ex 10 — Wine classification: 3 cultivator classes; implement One-vs-All
    (OneVsRestClassifier) around a scaled linear SVM, report test accuracy.
  - Ex 11 — California Housing SVR: compare linear vs RBF SVR; tune C, gamma
    and epsilon on a small subset with 3-fold CV (kernel SVMs scale poorly).

Vì sao cần so sánh 3 linear classifier / OVA / tune SVR? Ba estimator trong
Ex 9 cùng giải một bài toán phân loại tuyến tính nhưng khác objective (hinge
loss), khác solver (liblinear vs libsvm vs SGD) và khác cách điều chỉnh
regularization — nên ranh giới quyết định chỉ "gần giống" nhau, không trùng
số học tuyệt đối; đo agreement là cách kiểm chứng trực quan điều đó. Ex 10
chuyển sang đa lớp bằng One-vs-Rest: mỗi lớp thành một bài nhị phân riêng,
cho thấy SVM mở rộng thế nào khi số lớp > 2. Ex 11 là cầu nối sang hồi quy:
tune hyperparameter của kernel SVR trên dữ liệu thật nhưng phải cắt ngân sách
compute (subset + CV 3-fold) vì kernel SVM kém tuyến tính về số mẫu. Cả ba
cùng trả lời: khi nào một linear classifier là đủ, và khi nào phải trả giá
cho độ phức tạp hơn?

================================================================================
STAGE 2 — CODE FIRST
================================================================================
Toàn bộ mã thực nghiệm nằm trong 3 hàm exercise9 / exercise10 / exercise11
bên dưới — mỗi hàm in bảng metrics ra stdout và ghi CSV vào outputs/.
# CODE FIRST — Expected (CHAPTER5_RESULTS.md): Ex9 3 model 100% test acc,
#   agreement 1.0; Ex10 Wine OVA 97.78%.
Banner "# STAGE 2 — CODE FIRST ..." đặt ngay trên từng def exerciseN; khối
"Expected output" đặt ngay sau mỗi print (Ex9/Ex10 đã chạy offline xác minh;
Ex11 ghi rõ là chưa chạy vì cần Internet).

================================================================================
STAGE 3 — VISUAL INTUITION
================================================================================
Bảng ASCII so sánh 3 estimator (move/đúc từ mục "Kết quả thực nghiệm
Exercises 9–10" trong interactive_lesson_5_6.html):

  Estimator                     Vai trò                    Khi nào dùng
  ----------------------------------------------------------------------------
  LinearSVC                     linear SVM nhanh           tuyến tính; nhiều
                                (solver liblinear)         mẫu / cao chiều;
                                                           không cần SV indices
  SVC(kernel="linear")          SVM gốc (libsvm)           cần support_vectors_;
                                                           tập vừa, tuyến tính
  SGDClassifier(loss="hinge")   linear margin + SGD        very large / out-of-
                                                           core, incremental

  OneVsRestClassifier(LinearSVC) — Ex 10: nhân bản classifier 1-binary-per-class.

Số liệu đầy đủ (không gõ tay) đọc trực tiếp từ outputs/ đã có:
  - outputs/exercise9_linear_classifier_comparison.csv  (train/test acc 3 model)
  - outputs/exercise9_prediction_agreement.csv          (pairwise agreement)
  - outputs/exercise10_wine_ova_metrics.csv             (OVA Wine, n_estimators)
Kết quả chạy thực tế (đã xác minh offline, seed 42): cả 3 model Ex9 đạt
1.0/1.0 train/test acc và pairwise agreement = 1.0; Ex10 đạt 0.977778 test acc.

================================================================================
STAGE 4 — MATH INTUITION
================================================================================
Bảng chọn class + hinge loss (move từ CHAPTER5_THEORY.md §5 "Choosing
Scikit-Learn classes"):

  Estimator                      Vai trò              Scale vs mẫu   Out-of-core
  ----------------------------------------------------------------------------
  LinearSVC                      linear SVM hiệu quả   ~linear        Không
  SVC                            kernelized, phi       giữa quadratic  Không
                                 tuyến tính            và cubic
  SGDClassifier(loss="hinge")    margin lớn + SGD      ~linear        Có, incremental

Hinge loss (mọi classifier ở trên đều tối ưu biến thể của nó):
  L_hinge = max(0, 1 - t_i * f(x_i))
  (bên trong margin |t_i f(x_i)| >= 1 thì loss = 0; sai số tuyến tính bên ngoài).
Thời gian thực phụ thuộc solver, sparsity, tolerance, features và phần cứng;
LinearSVC KHÔNG có support_vectors_, SVC thì có.

================================================================================
STAGE 5 — MINIMAL DERIVATION
================================================================================
Tại sao prediction agreement ≈ 1.0 nhưng solver không trùng? (move từ
EXERCISE_SOLUTIONS.md item 9; structure WHY / WHAT / TRADE-OFFS)

  WHY   — Ex 9 dùng dataset blobs tách tuyến tính "dễ": cả 3 solver đều hội
          tụ tới cùng một vùng ranh giới khả dĩ, nên nearly mọi test point
          được gán cùng nhãn → agreement = 1.0 là HỆ QUẢ của bài toán dễ,
          không phải vì 3 thuật toán giống nhau.
  WHAT  — "Broadly similar, not numerically identical": cùng họ objective
          margin-based (hinge), nhưng khác solver (liblinear vs libsvm vs
          SGD), khác tolerance, khác cách regularization (C vs alpha) → weight
          vector và bias chỉ gần đúng, không khớp số học.
  TRADE-OFFS — agreement cao không loại bỏ khác biệt thực dụng: SVC cho
          support_vectors_, LinearSVC nhanh hơn với dữ liệu lớn/cao chiều,
          SGDClassifier chạy được out-of-core. Chọn theo nhu cầu (xem Stage 6),
          không theo "acc cao nhất" trong một split duy nhất.

================================================================================
STAGE 6 — ENGINEERING APPLICATION
================================================================================
"Important implementation notes" (move từ chapter5_complete/README.md):

  - LinearSVC là linear classifier nhanh nhưng KHÔNG expose support_vectors_;
    dùng SVC(kernel="linear") khi cần chỉ số vector hỗ trợ thật.
  - Trong binary SVM, decision_function() trả về signed confidence score;
    SVC(probability=True) ước lượng xác suất đã hiệu chuẩn (internal CV
    calibration) với chi phí tính toán thêm — confidence ≠ probability.
  - Lỗi vi phạm margin (y * f(x) < 1) không nhất thiết là misclassification
    (y * f(x) < 0).
  - C đánh đổi bề rộng margin / regularization với margin violations trên
    train: C nhỏ = regularization mạnh hơn.
  - Với RBF: gamma lớn = ảnh hưởng mỗi mẫu hẹp hơn, ranh giới bất thường
    hơn; C lớn = phạt margin violation mạnh hơn — cả hai đều có thể overfit.
  - LinearSVR scale tốt hơn SVR có kernel theo số mẫu (liên quan Ex 11).
================================================================================
"""
from pathlib import Path
import sys, argparse
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.datasets import make_blobs, load_wine, fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC, SVR
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir

# STAGE 2 — CODE FIRST: Exercise 9 — compare 3 linear estimators on blobs
def exercise9():
    X,y=make_blobs(n_samples=800,centers=[(-2,0),(2,0)],cluster_std=.55,random_state=42)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    models={
      "LinearSVC":make_pipeline(StandardScaler(),LinearSVC(C=1,dual="auto",random_state=42,max_iter=20000)),
      "SVC linear":make_pipeline(StandardScaler(),SVC(kernel="linear",C=1)),
      "SGD hinge":make_pipeline(StandardScaler(),SGDClassifier(loss="hinge",alpha=.001,max_iter=5000,tol=1e-5,random_state=42)),
    }
    rows=[]; preds={}
    for name,model in models.items():
        model.fit(Xtr,ytr); p=model.predict(Xte); preds[name]=p
        rows.append({"model":name,"train_accuracy":accuracy_score(ytr,model.predict(Xtr)),"test_accuracy":accuracy_score(yte,p)})
    names=list(preds)
    agreement=[]
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            agreement.append({"model_a":names[i],"model_b":names[j],"prediction_agreement":np.mean(preds[names[i]]==preds[names[j]])})
    pd.DataFrame(rows).to_csv(output_dir()/"exercise9_linear_classifier_comparison.csv",index=False)
    pd.DataFrame(agreement).to_csv(output_dir()/"exercise9_prediction_agreement.csv",index=False)
    print("Exercise 9\n",pd.DataFrame(rows).to_string(index=False))
    # Expected output (đã chạy offline, seed 42 — khớp CHAPTER5_RESULTS.md):
    #   model        train_accuracy  test_accuracy
    #   LinearSVC    1.0             1.0
    #   SVC linear   1.0             1.0
    #   SGD hinge    1.0             1.0
    print("Prediction agreement\n",pd.DataFrame(agreement).to_string(index=False))
    # Expected output (đã chạy offline): pairwise prediction_agreement = 1.0
    # cho cả 3 cặp (LinearSVC↔SVC, LinearSVC↔SGD, SVC↔SGD).

# STAGE 2 — CODE FIRST: Exercise 10 — Wine One-vs-Rest (OVA) scaled LinearSVC
def exercise10():
    data=load_wine(); Xtr,Xte,ytr,yte=train_test_split(data.data,data.target,test_size=.25,random_state=42,stratify=data.target)
    model=OneVsRestClassifier(make_pipeline(StandardScaler(),LinearSVC(C=1,dual="auto",random_state=42,max_iter=30000)))
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    row={"model":"OneVsRest(Scaled LinearSVC)","train_accuracy":accuracy_score(ytr,model.predict(Xtr)),"test_accuracy":accuracy_score(yte,pred),"n_estimators":len(model.estimators_)}
    pd.DataFrame([row]).to_csv(output_dir()/"exercise10_wine_ova_metrics.csv",index=False)
    print("Exercise 10 Wine\n",pd.DataFrame([row]).to_string(index=False))
    # Expected output (đã chạy offline, seed 42 — khớp CHAPTER5_RESULTS.md):
    #   test_accuracy = 0.977778 (97.78%), train_accuracy = 1.0, n_estimators = 3

# STAGE 2 — CODE FIRST: Exercise 11 — tune linear/RBF SVR on California Housing
def exercise11(max_train_samples=2000, n_iter=8):
    print("Fetching California Housing data (requires internet on first run)...")
    data=fetch_california_housing(as_frame=True)
    X=data.data; y=data.target
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    n=min(max_train_samples,len(Xtr)); X_small=Xtr.iloc[:n]; y_small=ytr.iloc[:n]
    pipeline=make_pipeline(StandardScaler(),SVR())
    params=[
        {"svr__kernel":["linear"], "svr__C":loguniform(0.1,100), "svr__epsilon":[.05,.1,.2,.5]},
        {"svr__kernel":["rbf"], "svr__C":loguniform(0.1,100), "svr__gamma":loguniform(1e-4,1), "svr__epsilon":[.05,.1,.2,.5]},
    ]
    search=RandomizedSearchCV(pipeline,params,n_iter=n_iter,cv=3,scoring="neg_root_mean_squared_error",random_state=42,n_jobs=-1,verbose=1)
    search.fit(X_small,y_small)
    best=search.best_estimator_
    # This deliberately evaluates on a bounded subset for reasonable runtime; adjust to None for all training rows.
    final_n=min(5000,len(Xtr)); final_model=best.fit(Xtr.iloc[:final_n],ytr.iloc[:final_n])
    pred=final_model.predict(Xte)
    row={"tuning_samples":n,"final_train_samples":final_n,"best_params":str(search.best_params_),
         "cv_rmse":-search.best_score_,"test_rmse":mean_squared_error(yte,pred)**.5,"test_mae":mean_absolute_error(yte,pred)}
    pd.DataFrame([row]).to_csv(output_dir()/"exercise11_california_svr_metrics.csv",index=False)
    print(pd.DataFrame([row]).to_string(index=False))
    # Expected output (CHƯA chạy offline — cần Internet cho fetch_california_housing;
    # theo README: best_params tùy search, cv_rmse ~ neg_root_mean_squared_error,
    # test_rmse/test_mae tính trên split giữ lại; số cụ thể phụ thuộc seed/version).

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--california",action="store_true",help="Run Exercise 11 on California Housing (downloads data)")
    parser.add_argument("--max-train-samples",type=int,default=2000)
    parser.add_argument("--n-iter",type=int,default=8)
    args=parser.parse_args()
    exercise9(); exercise10()
    if args.california: exercise11(args.max_train_samples,args.n_iter)

if __name__ == "__main__": main()
