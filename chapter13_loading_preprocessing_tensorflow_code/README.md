# Chapter 13 — Loading and Preprocessing Data with TensorFlow

Bộ lab thực hành Python độc lập, bám theo các chủ đề trong Chapter 13 của *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd Edition*.

> Đây là phần code thực hành được viết lại để học và chạy từng chủ đề; không phải bản sao nguyên văn code trong sách.

## Nội dung

| File | Chủ đề | Nội dung chính |
|---|---|---|
| `00_tf_data_api_basics.py` | tf.data fundamentals | `Dataset`, `from_tensor_slices`, `map`, `filter`, `shuffle`, `repeat`, `batch`, `padded_batch`, `cache`, `prefetch`, `zip` |
| `01_csv_input_pipeline.py` | CSV input pipeline | Chia dữ liệu thành nhiều CSV shard, `list_files`, `interleave`, `TextLineDataset`, `decode_csv`, chuẩn hóa, train regression model |
| `02_tf_data_performance_patterns.py` | Performance | Parallel `map`, cache, prefetch và đo thời gian minh họa |
| `03_tfrecord_raw_and_compression.py` | TFRecord | Ghi/đọc binary record và GZIP compression |
| `04_tfrecord_example_parse.py` | `tf.train.Example` | Serialize/parse, `FixedLenFeature`, `VarLenFeature`, parse theo batch, serialize tensor |
| `05_tfrecord_sequence_example.py` | `SequenceExample` | Context features và sequence feature lists |
| `06_keras_numeric_preprocessing.py` | Numeric preprocessing | `Normalization`, `Discretization`, `CategoryEncoding`; đóng gói preprocessing trong model |
| `07_keras_categorical_preprocessing.py` | Categorical preprocessing | `StringLookup`, `IntegerLookup`, `Hashing`, `CategoryEncoding`, `Embedding` |
| `08_text_vectorization_tfidf.py` | Text preprocessing | `TextVectorization`, vocabulary, token IDs, multi-hot, count, TF-IDF, n-grams |
| `09_keras_image_preprocessing.py` | Image preprocessing | `Resizing`, `Rescaling`, `CenterCrop`, augmentation layers |
| `10_tensorflow_datasets_mnist.py` | TFDS | `tfds.load`, train/validation/test split, `as_supervised`, shuffle/batch/cache/prefetch |
| `11_fashion_mnist_to_tfrecord_pipeline.py` | End-to-end exercise | Fashion-MNIST → TFRecord shards → efficient `tf.data` → Keras training + TensorBoard |
| `12_imdb_text_classification_tfds.py` | End-to-end text exercise | IMDB reviews qua TFDS, `TextVectorization`, `Embedding`, scaled mean embedding, sentiment classifier |
| `13_tensorflow_hub_sentence_embeddings.py` | TensorFlow Hub | Load pretrained sentence encoder qua `hub.KerasLayer` và gắn classification head |

## 1. Môi trường

Khuyến nghị dùng Python 3.10–3.12 và virtual environment. TensorFlow cần cài đúng phiên bản tương thích với Python và phần cứng của máy.

```bash
cd chapter13_loading_preprocessing_tensorflow_code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu chỉ muốn chạy các lab cơ bản, cần `tensorflow` và `numpy`. Ba lab dùng TFDS/TF Hub (lab 10, 12 dùng TFDS; lab 13 dùng TF Hub) cần cài thêm package tương ứng (đã có trong `requirements.txt`).

## 2. Chạy từng lab

```bash
python 00_tf_data_api_basics.py
python 01_csv_input_pipeline.py --epochs 5
python 02_tf_data_performance_patterns.py --items 200000
python 03_tfrecord_raw_and_compression.py
python 04_tfrecord_example_parse.py
python 05_tfrecord_sequence_example.py
python 06_keras_numeric_preprocessing.py --epochs 5
python 07_keras_categorical_preprocessing.py --epochs 3
python 08_text_vectorization_tfidf.py
python 09_keras_image_preprocessing.py
python 10_tensorflow_datasets_mnist.py --epochs 5
python 11_fashion_mnist_to_tfrecord_pipeline.py --epochs 5 --shards 8
python 12_imdb_text_classification_tfds.py --epochs 5
python 13_tensorflow_hub_sentence_embeddings.py
```

Các lệnh TFDS tải dữ liệu ở lần chạy đầu tiên. Lab TF Hub cũng cần internet để tải module đã chọn.

## 3. Thứ tự học đề xuất

1. `00` để hiểu Dataset và các phép biến đổi.
2. `01` + `02` để xây dựng và tối ưu pipeline CSV.
3. `03` → `04` → `05` để hiểu TFRecord, Example và SequenceExample.
4. `06` → `09` để học preprocessing numerical, categorical, text và image.
5. `10` để dùng dataset có sẵn qua TFDS.
6. `11` + `12` để làm hai bài toán tổng hợp cuối chương.
7. `13` để thử sử dụng pretrained encoder từ TensorFlow Hub.

## 4. Các nguyên tắc quan trọng

- `tf.data.Dataset` là streaming API; không thiết kế chủ yếu cho indexing hoặc slicing ngẫu nhiên.
- Thứ tự pipeline ảnh hưởng đến hiệu năng và ý nghĩa dữ liệu. Thông thường: đọc → parse/preprocess → cache (nếu phù hợp) → shuffle (training) → batch → prefetch.
- `cache()` có thể dùng RAM hoặc file tùy cách cấu hình; chỉ cache toàn bộ dữ liệu vào RAM khi dung lượng phù hợp.
- `prefetch(tf.data.AUTOTUNE)` giúp overlap chuẩn bị batch tiếp theo với model đang xử lý batch hiện tại.
- Dùng TFRecord khi profiling cho thấy đọc/parse dữ liệu là bottleneck hoặc cần format binary phù hợp. Không cần chuyển mọi dataset CSV sang TFRecord theo mặc định.
- `Example` phù hợp với một record có các feature; `SequenceExample` phù hợp với context kèm các feature list theo thời gian/chuỗi.
- Preprocessing layer trong model giúp giữ preprocessing nhất quán giữa training và serving. `adapt()` chỉ nên học thống kê/vocabulary trên training split để tránh leakage.
- `TextVectorization` của chương này là baseline text preprocessing; các mô hình NLP hiện đại thường cần tokenizer/architecture phù hợp hơn.

## 5. Output được tạo ra

Khi chạy các lab, dữ liệu sinh ra trong `data/`, model trong `models/`, và TensorBoard logs trong `logs/`. Các thư mục này có thể được xóa khi muốn chạy lại từ đầu.

Mở TensorBoard:

```bash
tensorboard --logdir logs
```

## 6. Lưu ý về validation

Các file được kiểm tra cú pháp Python (`py_compile`) và gói ZIP được kiểm tra integrity. Môi trường đóng gói hiện tại không có TensorFlow, TensorFlow Datasets hoặc TensorFlow Hub, nên các training/runtime lab chưa được thực thi ở đây. Hãy chạy trong virtual environment đã cài dependencies để kiểm tra runtime trên máy của bạn.
