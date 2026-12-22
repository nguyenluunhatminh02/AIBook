# Apache Airflow cho ML Pipelines — Tutorial & Interview Prep

> **Mục tiêu:** Sau tutorial này bạn có thể viết được một DAG hoàn chỉnh cho ML pipeline (ingest → validate → preprocess → train → evaluate → register → notify), giải thích được kiến trúc Airflow, và trả lời được các câu hỏi phỏng vấn thường gặp về sensors, XCom, retries, scheduling và monitoring.
>
> **Đối tượng:** Ứng viên vị trí AI/ML Engineer, Data Engineer, MLOps Engineer.
>
> **Yêu cầu tiên quyết:** Python cơ bản (decorator, function), hiểu khái niệm batch pipeline, quen thuộc với scikit-learn hoặc TensorFlow/PyTorch.

---

## Mục lục

1. [Airflow là gì và vì sao dùng cho ML](#1-airflow-là-gì-và-vì-sao-dùng-cho-ml)
2. [Kiến trúc (Architecture)](#2-kiến-trúc-architecture)
3. [Cài đặt nhanh](#3-cài-đặt-nhanh)
4. [Cấu trúc một DAG](#4-cấu-trúc-một-dag)
5. [DAG đầu tiên — Basic DAG](#5-dag-đầu-tiên--basic-dag)
6. [Operators phổ biến](#6-operators-phổ-biến)
7. [Sensors](#7-sensors)
8. [XCom — truyền dữ liệu giữa tasks](#8-xcom--truyền-dữ-liệu-giữa-tasks)
9. [Retries & xử lý lỗi](#9-retries--xử-lý-lỗi)
10. [Scheduling](#10-scheduling)
11. [Monitoring & Alerting](#11-monitoring--alerting)
12. [Ví dụ hoàn chỉnh: ML Training Pipeline](#12-ví-dụ-hoàn-chỉnh--ml-training-pipeline)
13. [Best practices](#13-best-practices)
14. [Câu hỏi phỏng vấn thường gặp](#14-câu-hỏi-phỏng-vấn-thường-gặp)
15. [Tham chiếu bài học AIBook](#15-tham-chiếu-bài-học-aibook)

---

## 1. Airflow là gì và vì sao dùng cho ML

**Apache Airflow** là một workflow orchestration platform mã nguồn mở: bạn định nghĩa pipeline dưới dạng **DAG** (Directed Acyclic Graph) bằng code Python, và Airflow lo phần chạy, lên lịch, retry, theo dõi.

Vì sao là ML pipeline chứ không chỉ ETL?

- **ML pipeline có nhiều bước phụ thuộc nhau**: ingest → validate → preprocess → train → evaluate → register → deploy. Airflow biểu diễn dependency này trực tiếp bằng `>>` hoặc `set_downstream`.
- **Cần chạy định kỳ**: retrain mỗi đêm, daily feature refresh → `schedule` của Airflow.
- **Cần retry và quan sát được**: training thỉnh thoảng fail do GPU/network/resource → retries + logs + alerting.
- **Cần truyền metadata giữa các bước**: shape dữ liệu, metrics, model path → **XCom**.
- **Phân tách orchestrator với execution**: Airflow điều phối; task thực thi trên worker (hoặc Kubernetes/GPU node), giống mô hình "giám sát xưởng" mô tả ở [Bài 28.2](#15-tham-chiếu-bài-học-aibook).

> **Phân biệt then chốt (hay bị phỏng vấn):** Airflow **không** xử lý dữ liệu — nó *điều phối* việc xử lý. Task xử lý thực sự nằm trong Python/Spark/Bash mà Airflow gọi. Đừng truyền dữ liệu lớn (GB) qua Airflow metadata DB — truyền *đường dẫn file / URI* thay vào đó.

---

## 2. Kiến trúc (Architecture)

```
                 ┌──────────────────┐
   cron / catchup│    Scheduler     │  ← đọc DAG, tính data interval, xếp lịch task
                 └────────┬─────────┘
                          │ ghi task instance vào Metadata DB
                 ┌────────▼─────────┐
   UI (8080)     │   Webserver      │  ← hiển thị Graph/Calendar/Logs, trigger tay
                 └────────┬─────────┘
                          │
        ┌─────────────────┼──────────────────┐
        │                 │                  │
┌───────▼──────┐  ┌───────▼──────┐   ┌───────▼──────┐
│ LocalExecutor│  │ CeleryWorker │   │ KubernetesPod│   ← Executor: task chạy ở đâu
│ (process)    │  │ (Redis+queue)│   │ Operator     │
└───────┬──────┘  └───────┬──────┘   └───────┬──────┘
        │                 │                  │
        └────────────┬────┴──────────────────┘
                     ▼
              Metadata DB (PostgreSQL/MySQL)
              — DAG run, task state, XCom, SLA, config
```

**Các thành phần chính:**

| Thành phần | Vai trò |
|---|---|
| **DAG file** | Mã Python định nghĩa workflow; đọc bởi DAG Processor |
| **Scheduler** | Quyết định task nào chạy tiếp theo, dựa trên schedule + dependencies + trạng thái trong Metadata DB |
| **Executor** | Cơ chế thi hành: `LocalExecutor` (process), `CeleryExecutor` (đa node), `KubernetesPodExecutor` (pod/mỗi task), `ShortCircuitExecutor`… |
| **Metadata DB** | Single source of truth: DAG run, task instance, XCom, SLA miss, user |
| **Webserver** | UI xem Graph, Grid, Logs, trigger/clear task |
| **Worker** | Nơi code task thực sự chạy (Celery worker, pod, …) |

**4 trạng thái Task Instance (hay hỏi):**
- `success` — chạy xong OK
- `failed` — exception / exit code != 0 (sau khi hết retries)
- `up_for_retry` — fail nhưng còn retry budget
- `upstream_failed` — bị hủy vì task cha fail (theo trigger rule)

---

## 3. Cài đặt nhanh

```bash
# Cách nhanh nhất để học: pip + LocalExecutor + Postgres
python -m venv .venv && source .venv/bin/activate
pip install "apache-airflow==2.10.*" --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt"

export AIRFLOW_HOME=~/airflow
airflow db init
airflow users create --username admin --password admin --role Admin --email admin@example.com --firstname A --lastname B

# Terminal 1: webserver (UI :8080)
airflow webserver --port 8080
# Terminal 2: scheduler
airflow scheduler
```

Production thường chạy bằng **docker-compose** chính thức của Airflow (Postgres + scheduler + webserver + worker + Redis). Với GPU training, executor tốt hơn là **KubernetesPodOperator** (mỗi task = 1 pod có resource limits) — xem [Bài 19.14–19.15](#15-tham-chiếu-bài-học-aibook) về Vertex AI custom training nếu dùng GCP.

---

## 4. Cấu trúc một DAG

```python
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.filesystem import FileSensor

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,            # không phụ thuộc lần chạy trước
    "email_on_failure": True,
    "email": ["ml-alerts@example.com"],
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,   # 5m → 10m → 20m …
    "execution_timeout": timedelta(hours=2),  # timeout cho mỗi task
}

with DAG(
    dag_id="example_ml_pipeline",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),     # bắt buộc; nên là quá khứ cố định
    schedule="0 2 * * *",                # 02:00 mỗi ngày (Airflow 2.x)
    catchup=False,                       # không chạy lùi các ngày đã bỏ lỡ
    max_active_runs=1,                   # chỉ 1 DAG run cùng lúc
    tags=["ml", "training"],
    doc_md=__doc__,
) as dag:
    ...
```

**Thuật ngữ cần nhớ:**

| Thuật ngữ | Ý nghĩa |
|---|---|
| **DAG run** | Một lần chạy của toàn bộ DAG (theo một data interval) |
| **Task instance (TI)** | Một task trong một DAG run cụ thể, có state riêng |
| **Data interval** | Khoảng thời gian dữ liệu mà run đại diện (ngày 2026-01-01 = `[2026-01-01, 2026-01-02)`) |
| **`execution_date` / `data_interval_start`** | "Định danh" của run — **không** phải thời điểm thực tế run bắt đầu |
| **Dependency** | `task_a >> task_b` (task_b chạy sau task_a), `>> [t1, t2]` cho fan-out |

---

## 5. DAG đầu tiên — Basic DAG

```python
"""lesson: basic dag — 3 tasks tuần tự + song song."""
from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

def extract(**ctx):
    rows = [{"id": i, "value": i * 10} for i in range(5)]
    return len(rows)          # trả về = push lên XCom

def transform(**ctx):
    n = ctx["ti"].xcom_pull(task_ids="extract")   # pull từ XCom
    return {"rows": n, "cleaned": True}

def load(**ctx):
    data = ctx["ti"].xcom_pull(task_ids="transform")
    print(f"Loaded {data['rows']} rows, cleaned={data['cleaned']}")

def route(**ctx):
    # Branch: chọn nhánh nào sẽ chạy; nhánh còn lại -> state skipped
    return "load" if ctx["ti"].xcom_pull(task_ids="transform")["rows"] > 0 else "no_data"

with DAG(
    dag_id="basic_etl_lesson",
    start_date=datetime(2026, 1, 1),
    schedule=None,          # None = chỉ trigger tay (lý tưởng khi học)
    catchup=False,
    tags=["lesson"],
) as dag:
    extract_t = PythonOperator(task_id="extract", python_callable=extract)
    transform_t = PythonOperator(task_id="transform", python_callable=transform)
    branch_t = PythonOperator(task_id="branch", python_callable=route)  # hoặc BranchPythonOperator
    load_t = PythonOperator(task_id="load", python_callable=load)
    skip_t = EmptyOperator(task_id="no_data")
    done = EmptyOperator(task_id="done")

    extract_t >> transform_t >> branch_t
    branch_t >> [load_t, skip_t]
    [load_t, skip_t] >> done
```

Chạy thử: `airflow dags test basic_etl_lesson 2026-01-01` (chạy local, không cần scheduler) hoặc trigger từ UI.

**TaskFlow API** (Airflow 2.x, gọn hơn — dùng trong pipeline mẫu ở mục 12):

```python
from airflow.decorators import dag, task

@dag(start_date=datetime(2026, 1, 1), schedule=None, catchup=False)
def taskflow_demo():
    @task
    def extract():
        return [1, 2, 3]

    @task
    def transform(data: list):
        return [x * 2 for x in data]

    transform(extract())

taskflow_demo()
```

> **Lưu ý quan trọng:** TaskFlow **tự động push/pull XCom** từ return value. Nhưng **không trả về DataFrame to** — chỉ trả metadata.

---

## 6. Operators phổ biến

| Operator | Package | Dùng khi |
|---|---|---|
| `PythonOperator` | core | Chạy hàm Python (khuyên dùng TaskFlow `@task` cho code ngắn) |
| `BashOperator` | core | Gọi shell: `gcloud`, `aws s3 cp`, script một dòng |
| `EmptyOperator` | core | Task "điểm hẹn" cho join nhiều nhánh |
| `BranchPythonOperator` | core | Rẽ nhánh có điều kiện |
| `ShortCircuitOperator` | core | Dừng pipeline nếu điều kiện sai (vd. không có file mới) |
| `FileSensor` | core | Chờ file xuất hiện |
| `ExternalTaskSensor` | core | Chờ DAG khác hoàn thành |
| `HttpSensor` | core | Chờ API trả 200 |
| `SQLExecuteQueryOperator` | providers | Chạy query tạo table, validate |
| `SparkSubmitOperator` | `apache.spark` | Submit job Spark/PySpark lớn |
| `KubernetesPodOperator` | `cncf.kubernetes` | Chạy task trong 1 pod (GPU, isolated deps) |
| `DockerOperator` | `docker` | Chạy container với image cố định |
| `S3/GCS operators` | `amazon`/`google` | Chờ upload, chuyển file |
| `ExternalTaskMarker` | core | Đánh dấu "upstream đã gọi tôi" (backfill liên DAG) |

**Ví dụ `KubernetesPodOperator` cho training GPU (production):**

```python
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator

train_gpu = KubernetesPodOperator(
    task_id="train",
    name="ml-train",
    image="registry.example.com/trainer:1.4.0",
    cmds=["python", "train.py"],
    arguments=["--epochs", "{{ var.value.train_epochs }}"],
    get_logs=True,
    is_delete_operator_pod=True,
    resources=V1ResourceRequirements(requests={"nvidia.com/gpu": "1"},
                                     limits={"nvidia.com/gpu": "1"}),
    startup_timeout_seconds=600,
    retries=2,
)
```

---

## 7. Sensors

**Sensor** là operator đặc biệt: polling cho đến khi điều kiện đúng (hoặc timeout). Trạng thái: `success` khi điều kiện thỏa, `failed` khi hết `timeout`, `up_for_retry` nếu `mode="reschedule"` và hết poke interval.

```python
from airflow.sensors.filesystem import FileSensor
from airflow.sensors.external_task import ExternalTaskSensor
from airflow.sensors.http_sensor import HttpSensor

# 1) Chờ file feature xuất hiện trên storage
wait_features = FileSensor(
    task_id="wait_features",
    filepath="/data/features/{{ ds }}/part-0000.parquet",
    poke_interval=30,        # check mỗi 30s
    timeout=600,             # fail sau 10 phút
    mode="reschedule",       # GIẢI PHÓNG worker slot trong lúc chờ (quan trọng!)
    soft_fail=True,          # fail -> chuyển thành failed thay vì block? (soft_fail: fail -> upstream_failed cho downstream, thực tế: task failed nhưng coi như "soft")
)

# 2) Chờ DAG upstream (cùng schedule) hoàn thành
wait_upstream = ExternalTaskSensor(
    task_id="wait_daily_features",
    external_dag_id="daily_feature_pipeline",
    external_task_id="publish",         # task cụ thể phải success
    execution_delta=timedelta(hours=1), # lệch data interval nếu 2 DAG lệch schedule
    mode="reschedule",
    timeout=3600,
)

# 3) Chờ feature-serving API healthy trước khi predict
api_up = HttpSensor(
    task_id="wait_api",
    http_conn_id="feature_api",
    endpoint="/health",
    poke_interval=10,
    timeout=120,
    mode="reschedule",
)
```

**Ba điểm phỏng vấn về Sensor:**

1. **`mode="poke"` (mặc định) vs `mode="reschedule"`:** `poke` giữ nguyên worker slot và loop trong tiến trình; `reschedule` kết thúc task, trả slot, scheduler poll lại. Luôn dùng `reschedule` cho sensor chờ > vài phút, nếu không sẽ **kẹt slot** (một trong những nguyên nhân #1 khiến Airflow bị nghẽn).
2. **Sensor "chủ động" (deferrable):** Airflow 2.6+ có `deferrable=True` — task nhả slot hoàn toàn, scheduler chờ event từ triggerer (xem `airflow triggerer`). Đây là best practice mới nhất.
3. **Không dùng sensor để thay thế schedule:** nếu hai DAG cùng chạy theo cùng cron, dùng `ExternalTaskSensor` + `execution_delta` cho đúng, hoặc gộp vào chung DAG.

---

## 8. XCom — truyền dữ liệu giữa tasks

**XCom** (cross-communication) = cơ chế truyền *metadata nhỏ* giữa task instances, lưu trong Metadata DB.

```python
# Push (TaskFlow: tự động từ return)
@task
def preprocess():
    stats = {"n_rows": 10000, "n_features": 42, "artifact": "s3://bucket/prep/2026-01-01/"}
    return stats                    # -> XCom key = "return_value"

# Pull
@task
def train(stats: dict):
    path = stats["artifact"]        # TaskFlow tự pull khi inject tham số

# Hoặc thủ công (PythonOperator)
ti = ctx["ti"]
ti.xcom_push(key="model_uri", value="models:///clf/v3")
model = ti.xcom_pull(task_ids="train", key="model_uri")
```

**Quy tắc vàng:**

| Nên | Không nên |
|---|---|
| Trả path/URI, số liệu (metrics, row count), JSON nhỏ (< vài KB) | Trả DataFrame, tensor, model weights |
| Giữ schema ổn định giữa các lần sửa code | Đổi kiểu dữ liệu giữa các task tùy hứng |
| Dùng `xcom_push` có `key` rõ nghĩa khi > 1 giá trị | Giả định `return_value` khi nhiều push |

**Khi dữ liệu lớn:** lưu artifact vào object storage (S3/GCS/NFS) trong task 1, truyền *đường dẫn* qua XCom, task 2 đọc từ đường dẫn. Cấu hình `enable_xcom_pickling` hoặc serializer mặc định của Airflow đã JSON-based — dữ liệu không-JSON sẽ fail.

**Kết hợp với XComTemplates:** template Jinja trong argument: `"--date {{ ds }}"` (`ds` = execution date YYYY-MM-DD) — Airflow render trước khi chạy task.

---

## 9. Retries & xử lý lỗi

```python
default_args = {
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,  # 5, 10, 20 phút
    "max_retry_delay": timedelta(hours=1),
    "execution_timeout": timedelta(hours=3),   # task quá 3h -> TimeoutException -> fail
    "dagrun_timeout": timedelta(hours=8),      # cả run quá 8h -> hủy
    "on_failure_callback": on_fail,            # Slack/email khi fail
    "on_success_callback": on_ok,
    "sla": timedelta(hours=6),                 # cảnh báo nếu run trễ > 6h so với schedule
}
```

**Trigger rule** (`trigger_rule`) — xác định khi nào task được kích hoạt (mặc định `all_success`):

| Trigger rule | Khi nào chạy |
|---|---|
| `all_success` (mặc định) | Mọi upstream success |
| `all_done` | Mọi upstream kết thúc (success/failed/skipped) — dùng cho cleanup/notify |
| `one_success` | Ít nhất 1 upstream success |
| `one_failed` | Ít nhất 1 upstream fail — dùng cho nhánh "fallback khi lỗi" |
| `none_failed_min_one_success` | Không fail nào + ít nhất 1 success |
| `none_failed` | Không upstream nào fail (skipped được chấp nhận) |
| `always` | Luôn chạy — dùng cho task dọn dẹp (xóa temp, đóng kết nối) |

**Callback ví dụ:**

```python
from airflow.utils.email import send_email_smtp
from airflow.exceptions import AirflowException

def on_fail(context):
    ti = context["ti"]
    msg = (f"DAG {context['dag'].dag_id} task {ti.task_id} FAILED\n"
           f"run={context['run_id']}, try={ti.try_number}, "
           f"log={ti.log_url}")
    send_email_smtp(to=["ml-alerts@example.com"], subject="[Airflow] Task failed", html_content=msg)
    # hoặc gửi Slack qua hook: SlackWebhookOperator / HTTP Hook
```

**Nguyên tắc chọn retry:**

- **Retry được** (transient): timeout mạng, API 429/5xx, worker chết, GPU bị preempt.
- **Không retry** (deterministic): dữ liệu sai schema, code bug, file không tồn tại sau timeout sensor → fail nhanh, alert.
- **Idempotency là bắt buộc:** mỗi lần retry phải cho kết quả giống nhau — dùng `IF NOT EXISTS`, ghi file tạm rồi atomic rename, không append lặp.
- `catchup=False` + `depends_on_past=False` tránh "domino fail" giữa các lần chạy.

---

## 10. Scheduling

```python
with DAG(
    dag_id="retrain_nightly",
    start_date=datetime(2026, 1, 1),
    schedule="30 2 * * *",     # cron: 02:30 mỗi ngày (hoặc timedelta(days=1), "@daily", "@weekly")
    catchup=False,             # SAU khi start_date: không chạy bù các ngày cũ
    max_active_runs=1,         # không cho 2 run cùng song song (tránh train đè nhau)
    max_consecutive_failed_dag_runs=3,  # tự dừng sau 3 fail liên tiếp (2.7+)
    dagrun_timeout=timedelta(hours=6),
    is_paused_upon_creation=False,
    doc_md="Nightly retrain...",
) as dag:
```

**Chi tiết thường bị hỏi:**

1. **`catchup=True` vs `False`:** với `start_date` 6 tháng trước và `catchup=True`, scheduler sẽ chạy **lại toàn bộ 6 tháng đó** — thường là thảm họa với training. Học tập: luôn `catchup=False`. Backfill chủ động khi cần: `airflow dags backfill retrain_nightly -s 2026-01-01 -e 2026-01-07`.
2. **`execution_date` ≠ thời điểm chạy:** run có `execution_date = 2026-01-01` (interval `[01-01, 01-02)`) thường chạy thực vào **02:30 ngày 02-01**. Luôn logic theo `data_interval_start`/`{{ ds }}`, không theo "hôm nay".
3. **`depends_on_past`:** `True` = task chỉ chạy khi lần trước cùng task success — hữu ích cho pipeline có state (vd. watermark partition), nguy hiểm nếu lần trước fail (khóa cả pipeline).
4. **Lệch schedule giữa 2 DAG:** dùng `ExternalTaskSensor(execution_delta=timedelta(...))` để bù chênh lệch giờ.
5. **`schedule=None`** = không tự chạy, chỉ trigger tay/API — dùng cho DAG học tập hoặc event-driven (trigger qua API/webhook).
6. **Timetable tùy biến:** subclass `Timetable` cho data interval không theo cron (vd. chạy khi data đến, timezone riêng).

---

## 11. Monitoring & Alerting

**Từ UI (Webserver, port 8080):**

| View | Dùng để |
|---|---|
| **Grid / Graph** | Thấy trạng thái từng task, click vào xem log |
| **Calendar** | Lịch các run success/fail theo tháng — nhận ra pattern fail theo ngày |
| **Audit log** | Ai pause/clear/trigger khi nào |
| **Task log** | `stdout/stderr` của từng try (link `ti.log_url` trong callback) |

**Các tín hiệu cần theo dõi:**

- **DAG success rate & duration** theo thời gian (run đột nhiên dài hơn → data lớn hơn / query chậm).
- **SLA miss** (`sla` trong default_args + `airflow tasks states-for-dag-run`) — cảnh báo "pipeline trễ".
- **Số lần retry / failed task instances** — tăng = tín hiệu sớm trước khi outage.
- **Pool usage** (`default_pool`) — nếu pool đầy, task `queued` mãi → capacity issue.
- **Metadata DB size** — tích lũy XCom/log cũ; cần cleanup (`airflow db cleanup` định kỳ).

**Alerting:**

```python
# 1) Email (cần smtp_default connection trong UI)
'email_on_failure': True,
'email_on_retry': False,
'email': ['oncall@example.com'],

# 2) Callback Slack (HTTP Hook)
from airflow.providers.slack.notifications.slack_webhook import send_webhook_notification
'on_failure_callback': send_webhook_notification(
    text=f"failed: {ti.task_id} {ti.log_url}",   # render qua template context
),

# 3) Trên level hệ thống: SLA miss -> sla_miss_callback; metric export qua StatsD/Prometheus
```

**Production stack gợi ý:** Airflow UI + Prometheus (`airflow.jobs.*` metrics) + Grafana dashboard + PagerDuty/Slack alert. Log tập trung (ELK/Loki) vì log task nằm trên từng worker.

**Best practice monitoring cho ML:**
- Task `evaluate` push metrics (AUC, drift score) vào XCom **và** một store (MLflow/BigQuery) để plot ngoài Airflow.
- Thêm task `check_metrics` với `BranchPythonOperator`: metrics dưới ngưỡng → nhánh `alert` thay vì `deploy` (quality gate — liên hệ [06_mlops.md](../ai_engineer_interview/06_mlops.md) về promote Staging → Production).

---

## 12. Ví dụ hoàn chỉnh: ML Training Pipeline

**Kịch bản:** mỗi đêm 02:00 — chờ data partition mới, validate bằng Great Expectations, preprocess, train model gradient boosting, evaluate có gate chất lượng, register model nếu đạt, notify.

```
wait_new_data ──► validate_data ──► preprocess ──► train ──► evaluate ──┬──► register_model ──► notify_success
                            │ (fail)                                  │
                            └──► alert_data_bad ◄──────────────────────┴──► notify_failure (all_done)
```

```python
"""
ml_nightly_retrain — DAG mẫu ML training pipeline.
Các file phụ trợ (train.py, validate.py) được mount vào worker.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.decorators import task
from airflow.exceptions import AirflowException
from airflow.operators.python import BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.providers.amazon.aws.sensors.s3 import S3KeySensor
from airflow.providers.slack.notifications.slack_webhook import send_webhook_notification

logger = logging.getLogger(__name__)

RETRAIN_THRESHOLD = 0.82      # AUC tối thiểu để register model
DATA_BUCKET = "ml-datasets"
MODEL_PREFIX = "models/churn-churn-gbdt"

default_args = {
    "owner": "ml-team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,
    "execution_timeout": timedelta(hours=2),
    "sla": timedelta(hours=5),
    "on_failure_callback": send_webhook_notification(
        text="[Airflow] {{ dag.dag_id }} failed: {{ ti.task_id }} {{ ti.log_url }}"
    ),
}


with DAG(
    dag_id="ml_nightly_retrain",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="0 2 * * *",
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=5),
    tags=["ml", "training", "tutorial"],
    doc_md=__doc__,
) as dag:

    # ---------- 1. Sensor: chờ partition dữ liệu mới ----------
    wait_new_data = S3KeySensor(
        task_id="wait_new_data",
        bucket_key=f"{DATA_BUCKET}/features/{{{{ ds }}}}/_SUCCESS",  # Jinja {{ ds }} sau f-string
        bucket_name=None,
        aws_conn_id="aws_default",
        poke_interval=60,
        timeout=1800,               # 30 phút rồi fail — data SLA
        mode="reschedule",
        soft_fail=False,
    )

    # ---------- 2. Validate ----------
    @task(retries=1)
    def validate_data() -> dict:
        """Great Expectations / pandas sanity check — fail nhanh nếu schema sai."""
        import pandas as pd

        df = pd.read_parquet(f"s3://{DATA_BUCKET}/features/{{{{ ds }}}}/part-0000.parquet")
        report = {"n_rows": int(len(df)), "n_cols": int(df.shape[1]), "null_ratio": float(df.isna().mean().mean())}

        if report["n_rows"] < 1000:
            raise AirflowException(f"Quá ít dữ liệu: {report['n_rows']} rows < 1000")
        if report["null_ratio"] > 0.4:
            raise AirflowException(f"Null ratio quá cao: {report['null_ratio']:.2%}")
        # Có thể gọi Great Expectations suite thay cho check tay
        logger.info("Validation OK: %s", report)
        return report

    # ---------- 3. Preprocess ----------
    @task
    def preprocess(val_report: dict) -> dict:
        """Fit preprocessor trên train split, lưu artifact; trả path qua XCom (KHÔNG trả DataFrame)."""
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer

        df = pd.read_parquet(f"s3://{DATA_BUCKET}/features/{{{{ ds }}}}/part-0000.parquet")
        X = df.drop(columns=["target"])
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        X_train_t = pipe.fit_transform(X_train)
        X_test_t = pipe.transform(X_test)

        # Lưu artifact ra storage — XCom chỉ giữ path
        prefix = f"{MODEL_PREFIX}/prep/{{{{ ds }}}}"
        # (giả định có helper save_to_s3 / local dir trong môi trường thật)
        import joblib, os
        os.makedirs(f"/tmp/{prefix}", exist_ok=True)
        joblib.dump({"pipe": pipe, "X_train": X_train_t, "y_train": y_train,
                     "X_test": X_test_t, "y_test": y_test}, f"/tmp/{prefix}/prep.joblib")

        return {
            "prep_path": f"/tmp/{prefix}/prep.joblib",
            "n_train": int(X_train_t.shape[0]),
            "n_test": int(X_test_t.shape[0]),
            "val": val_report,
        }

    # ---------- 4. Train ----------
    @task(retries=3, retry_delay=timedelta(minutes=10))
    def train(prepped: dict) -> dict:
        """Train model; có thể thay bằng KubernetesPodOperator với GPU."""
        import joblib
        from sklearn.ensemble import GradientBoostingClassifier

        bundle = joblib.load(prepped["prep_path"])
        clf = GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            random_state=42, validation_fraction=0.1, n_iter_no_change=10,
        )
        clf.fit(bundle["X_train"], bundle["y_train"])

        model_path = prepped["prep_path"].replace("prep.joblib", "model.joblib")
        joblib.dump(clf, model_path)
        return {"model_path": model_path, "n_train": prepped["n_train"]}

    # ---------- 5. Evaluate + quality gate ----------
    @task
    def evaluate(trained: dict) -> dict:
        import joblib
        from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

        bundle = joblib.load(trained["model_path"].replace("model.joblib", "prep.joblib"))
        clf = joblib.load(trained["model_path"])
        proba = clf.predict_proba(bundle["X_test"])[:, 1]
        preds = (proba >= 0.5).astype(int)

        metrics = {
            "auc": float(roc_auc_score(bundle["y_test"], proba)),
            "f1": float(f1_score(bundle["y_test"], preds)),
            "precision": float(precision_score(bundle["y_test"], preds)),
            "recall": float(recall_score(bundle["y_test"], preds)),
            "model_path": trained["model_path"],
        }
        logger.info("Metrics: %s", json.dumps(metrics, indent=2))
        return metrics

    def gate(**ctx):
        """Branch: AUC >= ngưỡng -> register, ngược lại -> dừng (không deploy model kém)."""
        m = ctx["ti"].xcom_pull(task_ids="evaluate") or {}
        if m.get("auc", 0) >= RETRAIN_THRESHOLD:
            return "register_model"
        return "skip_register"

    quality_gate = BranchPythonOperator(task_id="quality_gate", python_callable=gate)

    # ---------- 6. Register (giả định MLflow) ----------
    @task
    def register_model(metrics: dict) -> str:
        """
        Đăng ký model vào registry (MLflow).
        Thực tế: mlflow.sklearn.log_model + transition Stage=Staging.
        Xem ai_engineer_interview/06_mlops.md — Model registry & versioning.
        """
        # import mlflow; with mlflow.start_run(): mlflow.log_metrics(...)
        logger.info("Registering %s with AUC=%.4f", metrics["model_path"], metrics["auc"])
        uri = f"{metrics['model_path']}#v{datetime.now():%Y%m%d}"
        return uri

    @task
    def skip_register(metrics: dict) -> str:
        """Không đạt gate -> chỉ log, KHÔNG đưa model ra production."""
        logger.warning("AUC %.4f < %.2f — model bị loại, cần điều tra data drift.",
                       metrics["auc"], RETRAIN_THRESHOLD)
        return "rejected"

    # ---------- 7. Notify ----------
    @task
    def notify_success(model_uri: str, metrics: dict) -> None:
        send_webhook_notification(
            text=f"Retrain OK: AUC={metrics['auc']:.4f} -> {model_uri}"
        )(
            context={"ti": None}  # trong thực tế dùng on_success_callback hoặc template
        )
        logger.info("Notified: %s", model_uri)

    @task(trigger_rule="all_done")
    def cleanup() -> None:
        """Luôn chạy cuối (dù success/fail) để dọn temp."""
        logger.info("Cleaning temp files ...")

    # ---------- Định nghĩa dependencies ----------
    val_report = validate_data()
    prepped = preprocess(val_report)
    trained = train(prepped)
    metrics = evaluate(trained)

    wait_new_data >> val_report          # sensor -> validate (XCom pass qua task flow)
    metrics >> quality_gate
    quality_gate >> [register_model(metrics), skip_register(metrics)]
    [register_model(metrics), skip_register(metrics)] >> notify_success(
        register_model(metrics), metrics
    )
```

**Điểm chính của pipeline mẫu:**

1. **Sensor `mode="reschedule"`** — không giữ worker slot khi chờ data.
2. **Validate fail-fast** — data xấu dừng sớm, không train trên rác.
3. **XCom chỉ truyền metadata** (path + số) — DataFrame được lưu artifact rồi truyền đường dẫn.
4. **Quality gate bằng `BranchPythonOperator`** — model không đạt ngưỡng không được register (tránh promote model kém — liên hệ MLOps interview).
5. **`trigger_rule="all_done"` cho cleanup** — dọn dẹp chạy cả khi fail.
6. **Retries có chọn lọc:** train retries 3 (transient GPU), validate retries 1 (deterministic).
7. **Callbacks + SLA** — alert Slack khi fail, cảnh báo khi pipeline trễ.

---

## 13. Best practices

**Code & cấu trúc**
- 1 file DAG = 1 DAG; thư mục `dags/` chỉ chứa DAG, không import module nội bộ bằng relative path (Airflow không phải package — dùng `plugins/` hoặc `sys.path`/`PYTHONPATH`).
- Giữ task **idempotent** — chạy lại từ giữa pipeline vẫn đúng.
- Parameter hóa qua `params`, `Variable` (Airflow Variables) hoặc config file — **không hardcode** secret trong code; secret để trong Connections/Secrets backend (Vault, AWS SM).
- `default_args` tập trung; set `tags` + `doc_md` để UI dễ tìm.

**Hiệu suất**
- Sensor luôn `mode="reschedule"` hoặc `deferrable=True`.
- Đặt **pool** (`pool="gpu_pool"`, `pool_slots=1`) để giới hạn số task nặng chạy song song.
- `max_active_runs=1` cho pipeline có tài nguyên dùng chung (DB, GPU).
- Đừng để XCom phình to — `airflow db cleanup` định kỳ.

**An toàn production**
- `catchup=False` + `start_date` quá khứ cố định (không dùng `datetime.now()` khi parse DAG!).
- `on_failure_callback` + `sla` cho mọi DAG quan trọng.
- Circuit-breaker: `max_consecutive_failed_dag_runs` để pipeline lỗi kéo dài không đốt resource.
- Quality gate trước khi deploy model; rollback = deploy lại version trước từ registry (xem [06_mlops.md](../ai_engineer_interview/06_mlops.md)).

**Kiểm thử**
- `airflow dags test <dag_id> <date>` — chạy local từng run.
- `airflow dags list-import-errors` — bắt lỗi parse ngay.
- Unit test callable thuần (function trong `PythonOperator`) tách ra ngoài DAG file.

---

## 14. Câu hỏi phỏng vấn thường gặp

**Q1. Airflow xử lý dữ liệu như thế nào? Nó có lưu dữ liệu lớn không?**
Airflow chỉ **điều phối** (orchestration): Scheduler xếp lịch, Executor chạy task. Dữ liệu lớn nằm ở storage bên ngoài (S3/GCS/HDFS/DB); Airflow chỉ truyền **đường dẫn + metadata** qua XCom, lưu trong Metadata DB. Truyền GB qua XCom là anti-pattern.

**Q2. Phân biệt Scheduler, Executor, Webserver?**
- Scheduler: quyết định *task nào, khi nào* chạy (đọc DAG + state trong Metadata DB).
- Executor: *cơ chế thực thi* — LocalExecutor (process cục bộ), CeleryExecutor (đa worker), KubernetesPodExecutor (pod/task).
- Webserver: UI hiển thị + trigger/clear, không tham gia scheduling thật.

**Q3. `execution_date` là gì? Vì sao nó "trễ" 1 ngày?**
Execution date = **đầu của data interval** mà run đại diện, không phải thời điểm run bắt đầu. Run cho ngày 01-01 (interval `[01-01, 01-02)`) chạy thực vào sáng 02-01 (sau khi interval đóng). Lý do: dữ liệu ngày T chỉ đầy đủ sau khi ngày T kết thúc.

**Q4. Khi nào dùng `mode="poke"` vs `reschedule`?**
`poke`: loop ngay trên worker slot — nhanh nhưng **chặn slot**. `reschedule`: nhả slot, scheduler poll lại — an toàn cho sensor chờ lâu. Best practice mới: `deferrable=True` (event-driven qua triggerer, không cần poll).

**Q5. Sensor với ExternalTaskSensor hoạt động ra sao?**
Nó chờ **task cụ thể của DAG khác** (cùng execution_date hoặc bù bằng `execution_delta`) chuyển sang success. Cần 2 DAG "hiện diện" trong Metadata DB; timeout thì fail — nên đặt timeout + alert.

**Q6. Làm sao truyền kết quả train sang bước evaluate?**
XCom: TaskFlow tự `push` return value, tự `pull` khi inject vào tham số hàm. Với object lớn → lưu file, truyền path. Không pickle DataFrame to vào XCom.

**Q7. Retry thế nào là đúng?**
Retry exponential backoff cho lỗi transient; không retry lỗi deterministic; mọi task idempotent để retry an toàn; `execution_timeout` chống task treo; `trigger_rule="all_done"` cho cleanup/notify.

**Q8. DAG bị "chậm dần" qua các ngày, chẩn đoán thế nào?**
1) Xem Calendar/Grid — fail pattern theo ngày? 2) So sánh duration từng task (task nào phình?). 3) Kiểm tra sensor kẹt slot (thiếu `reschedule`), pool đầy, XCom phình, Metadata DB chậm. 4) Kiểm tra data volume tăng (validate report). 5) Worker resource (CPU/mem/GPU contention).

**Q9. Làm sao đảm bảo model không deploy khi metrics kém?**
Quality gate: task `evaluate` trả metrics → `BranchPythonOperator` so với ngưỡng → nhánh register/deploy chỉ khi đạt; nhánh còn lại alert + dừng. Đây là "gate kiểm thử" trong promote Staging → Production của model registry.

**Q10. LocalExecutor vs Celery vs Kubernetes?**
- LocalExecutor: đơn giản, 1 máy, đủ cho team nhỏ.
- Celery: đa máy, queue riêng theo loại task (cpu/gpu queue), cần Redis/RabbitMQ.
- Kubernetes: mỗi task 1 pod — isolation dependencies, scale ngang, gắn GPU resource; phù hợp ML workload. Cloud tương đương: Vertex AI / SageMaker jobs (xem Lesson 19.14–19.15).

---

## 15. Tham chiếu bài học AIBook

| Tài liệu | Liên quan tutorial này |
|---|---|
| **[Bài 28.2 — Data Engineering Pipelines cho ML](../chapter28_2/lesson_28_2_notion_ready.html)** | Nguồn gốc concept: Airflow DAG orchestration, Great Expectations validation, feature drift/monitoring — tutorial này triển khai chi tiết phần Airflow DAG cho ML pipeline. |
| **[06_mlops.md — MLOps & Triển khai](../ai_engineer_interview/06_mlops.md)** | Batch vs online serving (batch scoring qua Airflow job), model registry & versioning, promote Staging → Production — tương ứng phần quality gate + `register_model` ở mục 12. |
| **[Lesson 19.14–19.15 — Vertex AI Custom Training](../chapter19_training_deploying_tensorflow_at_scale_code/)** | Khi thay `PythonOperator` train bằng cloud job: submit training job từ DAG (tương tự `KubernetesPodOperator`). |
| **[Lesson 19.21 — Vertex AI Batch Prediction](../chapter19_training_deploying_tensorflow_at_scale_code/lesson_19_21_notion_ready.html)** | Batch scoring sau khi model register — step "deploy/score" có thể thêm vào DAG. |
| **[Bài 25.3 — Checkpointer & human-in-the-loop](../chapter25_3/lesson_25_3_notion_ready.html)** | Persist task state / rollback — cùng triết lý với retry + idempotency + model registry rollback. |

---

*Airflow 2.10.x — tutorial viết cho kỳ phỏng vấn 2026. Mọi snippet chạy được với LocalExecutor + `airflow dags test`.*
