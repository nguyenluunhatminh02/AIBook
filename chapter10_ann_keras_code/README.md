# Chapter 10 – Introduction to Artificial Neural Networks with Keras

Bộ lab Python này được biên soạn lại để học và thực hành các chủ đề của Chapter 10 trong *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd Edition)*.

**Đây là các ví dụ giáo dục độc lập, không phải bản sao nguyên văn code trong sách.** Notebook chính thức của tác giả được liên kết ở cuối README.

## 1. Cấu trúc bộ code

| File | Nội dung | Dependencies |
|---|---|---|
| `00_neurons_perceptron_backprop_numpy.py` | Artificial neuron, Heaviside, AND/OR, Perceptron, MLP giải XOR bằng backpropagation viết bằng NumPy | NumPy, Matplotlib |
| `01_sklearn_mlp_iris_classifier.py` | MLPClassifier, StandardScaler, multiclass classification trên Iris | scikit-learn |
| `02_sklearn_mlp_california_regressor.py` | MLPRegressor, StandardScaler, regression trên California Housing | scikit-learn |
| `03_fashion_mnist_sequential_classifier.py` | Keras Sequential API, Fashion-MNIST classification | TensorFlow |
| `04_california_housing_sequential_regression.py` | Keras Sequential API, Normalization layer, regression | TensorFlow, scikit-learn |
| `05_functional_api_wide_deep_multi_io.py` | Functional API, Wide & Deep, multiple inputs và multiple outputs | TensorFlow, scikit-learn |
| `06_subclassing_api_wide_deep.py` | Subclassing API với custom `tf.keras.Model` | TensorFlow, scikit-learn |
| `07_saving_callbacks_tensorboard.py` | Save/load model, checkpoints, EarlyStopping, custom callback, TensorBoard | TensorFlow |
| `08_mnist_learning_rate_finder.py` | Exponential learning-rate range test, lưu CSV và plot loss | TensorFlow, Matplotlib |
| `09_keras_tuner_search.py` | Hyperparameter tuning với RandomSearch hoặc Hyperband | TensorFlow, Keras Tuner |
| `10_deep_mnist_classifier.py` | Bài thực hành mở rộng: deep MLP cho MNIST, Dropout, checkpoint và TensorBoard | TensorFlow |

Các script có `--help` sẽ hiển thị tùy chọn command-line. Những script sử dụng California Housing cần kết nối internet lần đầu để tải dataset; có tùy chọn `--synthetic` để chạy demo với dữ liệu tổng hợp khi offline.

## 2. Cài đặt môi trường trên Linux

Nên chạy trong virtual environment riêng.

```bash
cd chapter10_ann_keras_code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Cài thư viện cơ bản:

```bash
python -m pip install -r requirements-core.txt
```

Cài TensorFlow cho các lab Keras:

```bash
python -m pip install -r requirements-tensorflow.txt
```

Cài thêm Keras Tuner cho lab hyperparameter search:

```bash
python -m pip install -r requirements-tuning.txt
```

Nếu TensorFlow không có wheel tương thích với Python đang dùng, hãy tạo virtual environment bằng phiên bản Python được TensorFlow hỗ trợ theo hướng dẫn cài đặt chính thức của TensorFlow, sau đó chạy lại lệnh cài đặt.

## 3. Chạy từng lab

### NumPy – Neurons, Perceptron và Backpropagation

```bash
python 00_neurons_perceptron_backprop_numpy.py
```

Script trình diễn AND/OR bằng threshold neurons, huấn luyện một Perceptron cho AND, rồi huấn luyện MLP 2–4–1 để giải XOR bằng backpropagation viết tường minh.

### Scikit-Learn – MLP classification

```bash
python 01_sklearn_mlp_iris_classifier.py
```

### Scikit-Learn – MLP regression

```bash
python 02_sklearn_mlp_california_regressor.py
```

Chạy offline với dữ liệu tổng hợp:

```bash
python 02_sklearn_mlp_california_regressor.py --synthetic
```

### Keras – Fashion-MNIST Sequential classifier

```bash
python 03_fashion_mnist_sequential_classifier.py --epochs 20
```

Chạy thử nhanh với tập con:

```bash
python 03_fashion_mnist_sequential_classifier.py --fast --epochs 2
```

### Keras – California Housing regression

```bash
python 04_california_housing_sequential_regression.py --epochs 30
```

Offline/quick run:

```bash
python 04_california_housing_sequential_regression.py --synthetic --fast --epochs 2
```

### Functional API – Wide & Deep, multiple inputs/outputs

```bash
python 05_functional_api_wide_deep_multi_io.py --synthetic --fast --epochs 2
```

### Subclassing API

```bash
python 06_subclassing_api_wide_deep.py --synthetic --fast --epochs 2
```

### Checkpoints, EarlyStopping và TensorBoard

```bash
python 07_saving_callbacks_tensorboard.py --fast --epochs 3
```

Mở TensorBoard trong terminal khác:

```bash
tensorboard --logdir outputs/chapter10/logs
```

### Learning-rate range test

```bash
python 08_mnist_learning_rate_finder.py --steps 250
```

### Keras Tuner

```bash
python 09_keras_tuner_search.py --tuner random --max-trials 5 --epochs 5 --fast
```

Hoặc Hyperband:

```bash
python 09_keras_tuner_search.py --tuner hyperband --epochs 8 --fast
```

### Deep MLP trên MNIST

```bash
python 10_deep_mnist_classifier.py --epochs 20
```

## 4. Output được lưu ở đâu?

Các model, checkpoint, TensorBoard event files, biểu đồ và CSV được lưu dưới:

```text
outputs/chapter10/
```

Một số files được tạo ra khi chạy:

```text
outputs/chapter10/
├── 00_neurons_activations_backprop.png
├── fashion_mnist_best.keras
├── california_housing_sequential.keras
├── wide_deep_functional.keras
├── wide_deep_subclassed.weights.h5
├── checkpoints/
├── logs/
├── mnist_learning_rate_finder.png
└── mnist_learning_rate_finder.csv
```

## 5. Nội dung chương được bao phủ

- Biological-inspired artificial neurons và threshold logic units.
- Perceptron, linear separability và XOR.
- Multilayer Perceptrons, activation functions và backpropagation.
- Scikit-Learn `MLPClassifier` và `MLPRegressor`.
- Keras Sequential API cho classification và regression.
- Functional API: Wide & Deep, multiple inputs và multiple outputs.
- Subclassing API.
- Save/load models, checkpoints, EarlyStopping, custom callbacks và TensorBoard.
- Exponential learning-rate range test.
- Keras Tuner RandomSearch và Hyperband.

## 6. Ghi chú kiểm thử

Các script NumPy và Scikit-Learn đã được chạy kiểm thử trong môi trường tạo bộ code. Các script TensorFlow/Keras và Keras Tuner đã được kiểm tra cú pháp Python, nhưng chưa được chạy training trong môi trường tạo file vì môi trường đó chưa cài TensorFlow/Keras Tuner. Bạn cần cài các dependencies tương ứng trước khi chạy các lab này.

## 7. Notebook chính thức của tác giả

Notebook gốc của Chapter 10 trong repository `ageron/handson-ml3`:

https://github.com/ageron/handson-ml3/blob/main/10_neural_nets_with_keras.ipynb

Repository cũng có hướng dẫn cài đặt và các notebook của những chương còn lại:

https://github.com/ageron/handson-ml3
