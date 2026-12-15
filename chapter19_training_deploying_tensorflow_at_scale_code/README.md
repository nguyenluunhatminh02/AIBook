# Chapter 19 — Training and Deploying TensorFlow Models at Scale

Bộ lab thực hành độc lập cho **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition), Chapter 19**. Đây là code giáo dục được viết lại để thực hành các kỹ thuật trong chương, không phải bản sao code độc quyền từ notebook của tác giả.

## Nội dung bộ lab

| Lab | Chủ đề | File |
|---|---|---|
| 00 | Kiểm tra TensorFlow, CPU/GPU, device placement | `scripts/00_environment_and_devices.py` |
| 01–03 | Train MNIST, export versioned SavedModel, inspect signature, inference trực tiếp | `scripts/01...` đến `03...` |
| 04–07 | TensorFlow Serving, REST, gRPC, rollout/rollback model version | `scripts/04...` đến `07...` |
| 08–09 | TFLite conversion: FP32, dynamic-range quantization, full INT8 calibration, inference comparison | `scripts/08...` và `09...` |
| 10–13 | GPU benchmark, Mirrored/CentralStorage, MultiWorkerMirrored, TPU | `scripts/10...` đến `13...` |
| 14–16 | Vertex AI custom training, job submission, hyperparameter tuning | `scripts/14...` đến `16...` |
| 17 | Distributed Keras Tuner worker | `scripts/17_distributed_keras_tuner.py` |
| 18 | Quantization-aware training (optional) | `scripts/18_quantization_aware_training_optional.py` |
| 19 | NumPy mô phỏng gradient averaging và pipeline stages | `scripts/19_parallelism_concepts_demo.py` |
| TFJS | Phân loại ảnh ngay trên browser bằng TensorFlow.js + MobileNet | `tfjs_demo/` |

Các phần về **PipeDream** và **Pathways** được giải thích trong chương như các kỹ thuật pipeline/model parallelism quy mô lớn; lab 19 là mô phỏng ý tưởng, không tuyên bố triển khai đầy đủ hai hệ thống nghiên cứu đó. Vertex AI, TPU, multi-worker và distributed tuning cần hạ tầng tương ứng.

## 1. Cài đặt môi trường local (Linux)

Khuyến nghị Python 3.10–3.12 trong virtual environment. Hãy kiểm tra ma trận hỗ trợ TensorFlow theo hệ điều hành/Python/GPU của máy trước khi cài đặt.

```bash
cd chapter19_training_deploying_tensorflow_at_scale_code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Kiểm tra thiết bị:

```bash
python scripts/00_environment_and_devices.py
```

Nếu TensorFlow không cài được trên phiên bản Python hiện tại, tạo môi trường bằng Python 3.10–3.12 theo phiên bản TensorFlow phù hợp. GPU NVIDIA còn cần driver/CUDA/cuDNN tương thích với TensorFlow build; lab sẽ tự chạy CPU khi không có GPU.

## 2. Train model và export SavedModel

```bash
python scripts/01_train_and_export_savedmodel.py   --model-name mnist --version 1 --epochs 3 --sample-size 12000
```

Lần đầu chạy, Keras tải MNIST dataset về cache. Preprocessing `Rescaling(1/255)` đã được đặt bên trong model, nên client gửi ảnh đầu vào dạng float32 trong khoảng 0–255; không cần normalize ở API consumer.

Kết quả chính:

```text
artifacts/
├── mnist_v1.keras
├── mnist_v1.json
└── models/mnist/1/
    ├── saved_model.pb
    └── variables/
```

Inspect signature và gọi SavedModel ngay trong Python:

```bash
python scripts/02_inspect_savedmodel.py --version 1
python scripts/03_native_savedmodel_predict.py --version 1
```

## 3. Chạy TensorFlow Serving bằng Docker Compose

Yêu cầu Docker Engine + Docker Compose plugin. Sau lab 01:

> **CẢNH BÁO BẢO MẬT — CHỈ HỌC TẬP LOCAL, KHÔNG EXPOSE PUBLIC**
>
> Lệnh `docker compose up` bên dưới publish **REST :8501** và **gRPC :8500** ra host máy bạn **không có TLS, không có authentication**. Lab này **chỉ dành cho học tập trên máy local**. **Tuyệt đối không expose ra public internet** nếu chưa có **TLS, authentication và firewall**.

```bash
docker compose up -d
docker compose logs -f tensorflow-serving
```

Kiểm tra model:

```bash
curl http://localhost:8501/v1/models/mnist
python scripts/04_check_tfserving_status.py
```

Gọi REST API:

```bash
python scripts/05_tfserving_rest_client.py
```

REST endpoint mặc định:

```text
POST http://localhost:8501/v1/models/mnist:predict
```

Optional gRPC client:

```bash
python -m pip install -r requirements-serving.txt
python scripts/06_tfserving_grpc_client.py
```

REST dùng JSON nên đơn giản và dễ tích hợp. gRPC dùng Protocol Buffers + HTTP/2, phù hợp hơn khi payload lớn hoặc latency/bandwidth quan trọng.

## 4. Model versioning, rollout và rollback

Train version 2 (dùng seed/hidden units khác để tạo một model khác):

```bash
python scripts/01_train_and_export_savedmodel.py   --model-name mnist --version 2 --epochs 3 --sample-size 12000   --seed 123 --hidden-units 192
```

Kiểm tra các version:

```bash
python scripts/07_model_version_rollout.py --versions 1,2
```

TF Serving theo dõi model repository và có thể chuyển traffic sang phiên bản mới. Để rollback, giữ lại version 1 và đưa version 2 ra khỏi model repository (ví dụ đổi tên thư mục `2` thành `2.disabled`), sau đó chờ server reload và xác nhận status. Đừng xóa phiên bản cuối cùng đang chạy trước khi xác nhận version tốt còn tồn tại.

```bash
mv artifacts/models/mnist/2 artifacts/models/mnist/2.disabled
python scripts/04_check_tfserving_status.py
```

### Mô phỏng scale-out với 2 TF Serving replicas

Sau khi có model version 1:

> **CẢNH BÁO BẢO MẬT — CHỈ HỌC TẬP LOCAL, KHÔNG EXPOSE PUBLIC**
>
> Lệnh `docker compose -f docker-compose.scale.yml up` bên dưới publish **nginx :8080** (chặn tới **REST :8501** / **gRPC :8500** của TF Serving) ra host máy bạn **không có TLS, không có authentication**. Lab này **chỉ dành cho học tập trên máy local**. **Tuyệt đối không expose ra public internet** nếu chưa có **TLS, authentication và firewall**.

```bash
docker compose -f docker-compose.scale.yml up -d
curl http://localhost:8080/v1/models/mnist
```

Nginx cân bằng tải REST requests qua hai TF Serving containers. Đây là cấu hình lab tối giản, chưa bao gồm TLS, auth, health-check nâng cao hoặc production observability.

Khi xong:

```bash
docker compose down
docker compose -f docker-compose.scale.yml down
```

## 5. TFLite và quantization

```bash
python scripts/08_convert_to_tflite.py
python scripts/09_compare_tflite_inference.py --variant fp32
python scripts/09_compare_tflite_inference.py --variant dynamic_range
python scripts/09_compare_tflite_inference.py --variant full_int8
```

Ba bản chuyển đổi:

- **FP32**: baseline TFLite.
- **Dynamic-range quantization**: quantize weights sau training; giảm kích thước nhưng không nhất thiết cải thiện RAM/latency như full integer inference.
- **Full INT8**: dùng representative dataset để calibration activation, ép operator INT8 và IO INT8.

Đánh đổi accuracy/latency/kích thước phải được đo trên thiết bị mục tiêu. Quantization-aware training là lab optional 18; TensorFlow Model Optimization có thể không tương thích với mọi phiên bản Keras 3.

## 6. GPU và distributed training

```bash
python scripts/10_gpu_benchmark.py --size 2048 --repeats 5
python scripts/11_mirrored_vs_central_storage.py --strategy mirrored
python scripts/11_mirrored_vs_central_storage.py --strategy central_storage
python scripts/19_parallelism_concepts_demo.py
```

`MirroredStrategy` phù hợp data parallelism trên nhiều GPU cùng máy. `CentralStorageStrategy` minh họa kiểu tập trung biến/parameters. Thời gian chạy chỉ có ý nghĩa so sánh nếu có thiết bị tương đương và workload đủ lớn.

### Multi-worker

Lab 12 cần cấu hình `TF_CONFIG` chính xác cho từng worker. Ví dụ cấu trúc (thay IP/port theo mạng riêng của bạn):

```bash
export TF_CONFIG='{"cluster":{"worker":["10.0.0.1:12345","10.0.0.2:12345"]},"task":{"type":"worker","index":0}}'
python scripts/12_multiworker_mirrored_train.py
```

Chạy trên worker thứ hai với cùng cluster spec nhưng `index` là `1`. Các tiến trình phải truy cập được nhau trên mạng và chạy cùng code/config nhất quán. Không chạy ví dụ này trên laptop một tiến trình rồi kỳ vọng nó tự tạo cluster.

### TPU

Lab 13 chỉ dùng được trong môi trường được cấp TPU (ví dụ TPU runtime phù hợp trên Colab hoặc Cloud TPU):

```bash
python scripts/13_tpu_training.py
```

## 7. Vertex AI (cloud, có thể tính phí)

Cài optional deps:

```bash
python -m pip install -r requirements-cloud.txt
```

Thiết lập Google Cloud project, bật Vertex AI API, tạo GCS staging bucket, xác thực bằng Application Default Credentials và kiểm tra quotas/region trước khi chạy. Không commit credentials hoặc service-account key vào repo.

Dry-run config:

```bash
python scripts/15_vertex_submit_custom_job.py   --project YOUR_PROJECT_ID --location us-central1   --staging-bucket gs://YOUR_BUCKET
```

Chỉ khi đã kiểm tra chi phí và chủ động muốn tạo cloud resource mới thêm `--execute`.

Sau khi huấn luyện, `15_vertex_submit_custom_job.py` chỉ deploy endpoint khi có cả `--execute --deploy`. Gọi endpoint đã deploy:

```bash
python scripts/20_vertex_endpoint_predict.py \
  --project YOUR_PROJECT_ID --location us-central1 --endpoint-id YOUR_ENDPOINT_ID
```

Batch prediction sử dụng một file JSONL input nằm trên GCS:

```bash
python scripts/21_vertex_batch_predict.py \
  --project YOUR_PROJECT_ID --location us-central1 --model-id YOUR_MODEL_ID \
  --input-uri gs://YOUR_BUCKET/input.jsonl --output-uri gs://YOUR_BUCKET/predictions/
```

Lệnh trên là dry-run; thêm `--execute` để tạo batch job thực tế.

Hyperparameter tuning cũng có dry-run mặc định:

```bash
python scripts/16_vertex_hyperparameter_tuning.py   --project YOUR_PROJECT_ID --location us-central1   --staging-bucket gs://YOUR_BUCKET --max-trials 12 --parallel-trials 2
```

Để submit thật, thêm `--execute`. Mỗi trial tạo training workload, nên giới hạn số trial/parallel trial và xóa endpoint/model/job/bucket không còn sử dụng.

Distributed Keras Tuner lab 17 cần nhiều worker process/máy, cài `requirements-tuning.txt`, và set đủ ba biến `KERASTUNER_TUNER_ID`, `KERASTUNER_ORACLE_IP`, `KERASTUNER_ORACLE_PORT` trên mỗi worker. Không chạy single worker nếu mục tiêu là distributed experiment.

## 8. TensorFlow.js browser demo

Chạy HTTP server tĩnh từ thư mục project:

```bash
python -m http.server 8000
```

Mở `http://localhost:8000/tfjs_demo/`, chọn ảnh và xem MobileNet top-5 predictions. Trình duyệt tải TensorFlow.js và pretrained MobileNet từ CDN; cần Internet lần đầu. Inference chạy ngay trong browser.

## 9. Quantization-aware training (optional)

```bash
python -m pip install -r requirements-qat.txt
python scripts/18_quantization_aware_training_optional.py
```

Lab này phụ thuộc khả năng tương thích `tensorflow-model-optimization` với TensorFlow/Keras đang cài. Nếu API không tương thích, tạo môi trường riêng với bộ phiên bản được hỗ trợ và giữ môi trường chính không thay đổi.

## Danh sách kiểm tra cuối chương

- [ ] Export SavedModel với `serving_default` signature.
- [ ] Inspect SavedModel bằng Python và `saved_model_cli`.
- [ ] Run TF Serving Docker container.
- [ ] Query model bằng REST; thử gRPC khi có dependencies.
- [ ] Mở rộng TF Serving qua hai replicas và Nginx (lab cấu hình minh họa).
- [ ] Deploy version 2, kiểm tra traffic/model status và rollback về version 1.
- [ ] Convert model sang TFLite; so sánh FP32/dynamic-range/full INT8.
- [ ] Chạy browser demo bằng TensorFlow.js.
- [ ] Đo CPU/GPU và hiểu `MirroredStrategy`/`CentralStorageStrategy`.
- [ ] Đọc `TF_CONFIG` và hiểu yêu cầu đồng bộ worker.
- [ ] Hiểu khác biệt model parallelism, data parallelism và pipeline parallelism.
- [ ] Thực hành Vertex AI dry run; chỉ submit thật khi đã kiểm tra cost/quotas.
- [ ] Thử online endpoint prediction và batch prediction trên Vertex AI.

## Validation và giới hạn đã biết

- Toàn bộ Python scripts được kiểm tra cú pháp bằng `py_compile`.
- Lab NumPy-only (19) được chạy thử; output được kiểm tra.
- TensorFlow, TensorFlow Serving, Vertex AI SDK, Keras Tuner và TF-MOT không có sẵn trong môi trường build của bộ code này, nên các lab phụ thuộc chúng chưa được train/inference end-to-end tại đây.
- Docker/Google Cloud/TPU/multi-worker tests phải chạy trong môi trường tương ứng. Bộ code không tự tạo cloud resources.
- TensorFlow/TF Serving container tags và Vertex AI prebuilt containers có thể thay đổi; khi triển khai thực tế, đối chiếu compatibility hiện hành của môi trường bạn chọn.


### Lưu ý phiên bản Vertex AI

Các URI container trong ví dụ Vertex AI được giữ theo mẫu học tập/book-era để minh họa API. Vòng đời prebuilt training/prediction images thay đổi; một số TensorFlow image đời cũ có ngày hết hỗ trợ/khả dụng. Trước khi bật `--execute`, hãy kiểm tra danh sách image và lịch hỗ trợ chính thức; nếu image không còn được hỗ trợ, hãy dùng custom container tương thích với phiên bản TensorFlow/Python bạn đã kiểm thử. Tài liệu Google Cloud hiện công bố riêng danh sách training và prediction images, cùng ngày end-of-availability.

- Vertex AI training containers: https://cloud.google.com/vertex-ai/docs/training/pre-built-containers
- Vertex AI prediction containers: https://cloud.google.com/vertex-ai/docs/predictions/pre-built-containers
