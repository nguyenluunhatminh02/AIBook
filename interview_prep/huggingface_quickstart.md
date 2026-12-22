# Hugging Face Quickstart — Guide phỏng vấn

> Tài liệu ôn tập phỏng vấn: **Transformers**, **Datasets**, **Tokenizers**, **Trainer API**, **fine-tuning** và **pushing to Hub**.
> Ngôn ngữ: tiếng Việt (đầy đủ dấu), thuật ngữ kỹ thuật giữ nguyên tiếng Anh.
> Liên hệ bài học AIBook ở cuối mỗi chương.

---

## Mục lục

1. [Tổng quan hệ sinh thái Hugging Face](#1-tổng-quan-hệ-sinh-thái-hugging-face)
2. [Cài đặt môi trường](#2-cài-đặt-môi-trường)
3. [Transformers — `pipeline` và Auto classes](#3-transformers--pipeline-và-auto-classes)
4. [Tokenizers — thư viện riêng của Hugging Face](#4-tokenizers--thư-viện-riêng-của-hugging-face)
5. [Datasets — tải và xử lý dữ liệu](#5-datasets--tải-và-xử-lý-dữ-liệu)
6. [Trainer API — huấn luyện chuẩn hóa](#6-trainer-api--huấn-luyện-chuẩn-hóa)
7. [Fine-tuning một model hoàn chỉnh](#7-fine-tuning-một-model-hoàn-chỉnh)
8. [Pushing to Hub — chia sẻ model & dataset](#8-pushing-to-hub--chia-sẻ-model--dataset)
9. [Câu hỏi phỏng vấn thường gặp](#9-câu-hỏi-phỏng-vấn-thường-gặp)
10. [Bảng lỗi thường gặp (red flags)](#10-bảng-lỗi-thường-gặp-red-flags)
11. [Tham chiếu bài học AIBook](#11-tham-chiếu-bài-học-aibook)

---

## 1. Tổng quan hệ sinh thái Hugging Face

Hugging Face (HF) cung cấp các thư viện Python lõi quanh một Hub trung tâm:

| Thư viện / thành phần | Vai trò | API chính |
|---|---|---|
| **`transformers`** | Load/pretrained model + inference | `pipeline`, `AutoTokenizer`, `AutoModel*`, `Trainer` |
| **`datasets`** | Tải, xử lý, cache dataset dạng Apache Arrow | `load_dataset`, `Dataset.map`, `DatasetDict` |
| **`tokenizers`** | Tokenizer nhanh (Rust backend) | `Tokenizer`, `BPE`, `WordPiece`, `train_from_iterator` |
| **`Trainer`** | Vòng lặp train/eval/save trừu tượng | `Trainer`, `TrainingArguments` |
| **`accelerate`** | Backend phân tán (GPU/TPU, mixed precision, FSDP) | `Accelerator` — `Trainer` dùng nó bên dưới |
| **`evaluate`** | Metric chuẩn hóa | `evaluate.load("accuracy")` |
| **Hugging Face Hub** | Kho model/dataset/spaces; versioning; auth | `huggingface_hub` (`hf-cli`, `push_to_hub`) |

**Trục cốt lõi để nhớ:**

```
raw text  →  Tokenizer  →  input_ids / attention_mask  →  Model  →  logits  →  metric
                ↑                         ↑
           tokenizers lib           transformers Auto classes
                ↓
           datasets lib (map batched, cache Arrow)
```

**Hai cách dùng `transformers` (hay bị phỏng vấn):**

1. **Inference nhanh** — `pipeline("sentiment-analysis", model=...)`: code 3 dòng, phù hợp cho demo/prod đơn giản.
2. **Huấn luyện / kiểm soát chi tiết** — tự dùng `AutoTokenizer` + `AutoModelFor*` + `Trainer` (hoặc loop PyTorch thuần): cần khi fine-tune, custom loss, custom metric.

---

## 2. Cài đặt môi trường

```bash
# Bộ cơ bản (inference)
pip install transformers datasets tokenizers huggingface_hub accelerate evaluate

# Backend framework (chọn 1; Trainer hiện đại ưu tiên PyTorch)
pip install torch          # PyTorch — backend chính cho Trainer trong các lab AIBook
# hoặc
pip install tensorflow     # một số model vẫn có TF weights
```

Đăng nhập Hub (chỉ cần khi push/pull private):

```bash
huggingface-cli login
# hoặc trong Python:
from huggingface_hub import login
login(token="hf_...")   # KHÔNG commit token vào repo
```

Env var thay thế: `HF_TOKEN=hf_...`.

**Lưu ý version:** API của `transformers` đổi theo major version (ví dụ `evaluation_strategy` → `eval_strategy`, `tokenizer=` → `processing_class=` trong `Trainer`). Luôn kiểm tra model card + docs phiên bản đang cài.

---

## 3. Transformers — `pipeline` và Auto classes

### 3.1. `pipeline` — inference nhanh nhất

```python
from transformers import pipeline

# Sentiment analysis (DistilBERT fine-tuned SST-2)
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)
print(classifier("Hugging Face makes NLP accessible."))
# [{'label': 'POSITIVE', 'score': 0.9998}]

# Text generation
generator = pipeline("text-generation", model="openai-community/gpt2")
print(generator("The future of AI is", max_new_tokens=30))

# Fill-mask (BERT-style MLM)
filler = pipeline("fill-mask", model="google-bert/bert-base-uncased")
print(filler("The answer is <mask>."))
```

`pipeline` tự làm: tải tokenizer + model đúng architecture cho task, batch, pad, chuyển tensor, post-process kết quả.

**Task hay gặp:** `sentiment-analysis`, `text-generation`, `fill-mask`, `token-classification` (NER), `question-answering`, `summarization`, `translation`, `zero-shot-classification`, `image-classification`, `automatic-speech-recognition`.

### 3.2. Auto classes — cách kiểm soát đầy đủ

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

text = "This movie was fantastic!"
encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256,
                     padding="max_length")
# encoded: input_ids [1, 256], attention_mask [1, 256], token_type_ids (BERT)

with torch.no_grad():
    outputs = model(**encoded)
logits = outputs.logits            # [1, num_labels]
probs = torch.softmax(logits, dim=-1)
pred = torch.argmax(probs, dim=-1)
print(tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=True))
```

**`Auto*` classes phân giải architecture từ `config.json` trên Hub:**

| Class | Dùng cho |
|---|---|
| `AutoTokenizer` | Tokenizer khớp model |
| `AutoModel` | Backbone trả `last_hidden_state` (feature extraction) |
| `AutoModelForCausalLM` | GPT-2, LLaMA... (generative) |
| `AutoModelForMaskedLM` | BERT MLM |
| `AutoModelForSequenceClassification` | Phân loại câu |
| `AutoModelForTokenClassification` | NER |
| `AutoModelForQuestionAnswering` | extractive QA |
| `AutoProcessor` / `AutoModelForImageClassification` | Vision / multimodal |

**Generation với `generate()`:**

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
inputs = tok("Machine learning is", return_tensors="pt")
out = model.generate(
    **inputs,
    max_new_tokens=40,
    do_sample=True,
    top_p=0.95,
    top_k=50,
    temperature=0.8,
    pad_token_id=tok.eos_token_id,
)
print(tok.decode(out[0], skip_special_tokens=True))
```

Các tham số phỏng vấn hay hỏi: `temperature`, `top_p` (nucleus sampling), `top_k`, `repetition_penalty`, `num_beams` (beam search), `max_new_tokens` vs `max_length`.

### 3.3. Attention mask, padding, đặc biệt với BERT/GPT

- **Padding:** GPT-2 không có `pad_token` mặc định → set `tokenizer.pad_token = tokenizer.eos_token` trước khi generate.
- **Causal LM:** dùng `attention_mask` đúng để model không nhìn token padding — nếu mask sai, kết quả lệch.
- **Truncation:** luôn đặt `truncation=True` khi input có thể dài hơn `model_max_length`.

---

## 4. Tokenizers — thư viện riêng của Hugging Face

`tokenizers` là thư viện độc lập (backend Rust), `transformers` dùng nó bên dưới. Biết nó giúp trả lời câu hỏi "tokenizer train thế nào / vì sao nhanh".

### 4.1. Cấu trúc một Tokenizer

```python
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace

tok = Tokenizer(WordPiece(unk_token="[UNK]"))
tok.pre_tokenizer = Whitespace()

trainer = WordPieceTrainer(vocab_size=30000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
tok.train_from_iterator(["the cat sat on the mat", "dogs are great pets"], trainer=trainer)

encoding = tok.encode("the cat sat")
print(encoding.ids, encoding.tokens)
# [1, 2, 3] ['the', 'cat', 'sat']
```

### 4.2. Các thuật toán tokenization

| Thuật toán | Đặc điểm | Model tiêu biểu |
|---|---|---|
| **WordPiece** | Greedy longest-match-first, `##` prefix cho subword | BERT, DistilBERT |
| **BPE** (byte-level) | Merge cặp byte/lần xuất hiện nhiều nhất | GPT-2/3/4, RoBERTa |
| **SentencePiece / Unigram** | Unigram probabilistic; không cần pre-tokenize whitespace; hỗ trợ nhiều ngôn ngữ | T5, LLaMA, XLNet |
| **Fast Tokenizer** | `BertTokenizerFast`... backend Rust, hỗ trợ `offset_mapping`, `batch_encode_plus` nhanh | tất cả `*TokenizerFast` |

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
enc = tok("Hugging Face is great!", return_offsets_mapping=True)
print(tok.convert_ids_to_tokens(enc["input_ids"]))
# ['[CLS]', 'hugging', 'face', 'is', 'great', '!', '[SEP]']
print(enc["offset_mapping"].tolist())
# [(0,0), (0,7), (8,12), (13,15), (16,21), (21,22), (0,0)]
```

**Điểm phỏng vấn hay gặp:**
- Subword làm OOV (out-of-vocabulary) gần như biến mất; từ hiếm bị cắt thành nhiều token → tăng sequence length.
- `token_type_ids`: 0/1 đánh dấu câu A/B (NSP của BERT); GPT không dùng.
- Special tokens: `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `<s>`, `</s>`, `<bos>`, `<eos>` — tùy model.

---

## 5. Datasets — tải và xử lý dữ liệu

### 5.1. Cơ bản

```python
from datasets import load_dataset

# Load dataset theo tên Hub (cache về ~/.cache/huggingface)
raw = load_dataset("imdb")            # DatasetDict: keys 'train', 'test'
print(raw)
# DatasetDict({train: Dataset(num_rows=25000, features=['text','label']), test: ...})

print(raw["train"][0]["text"][:200])
print(raw["train"].features["label"])   # ClassLabel(num_classes=2)
```

### 5.2. Xử lý: `map`, `select`, `train_test_split`

```python
from datasets import load_dataset

raw = load_dataset("imdb")

# Tokenize batched — RẤT nhanh vì chạy theo batch, không Python loop từng mẫu
tok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")

def tokenize_fn(batch):
    return tok(batch["text"], truncation=True, max_length=256)

tokenized = raw.map(tokenize_fn, batched=True, remove_columns=["text"])
# remove_columns bỏ cột text thô → tiết kiệm RAM, chỉ giữ input_ids/attention_mask/label

# Dataset nhỏ cho demo nhanh
small = tokenized["train"].select(range(1000))

# Tách validation
split = tokenized["train"].train_test_split(test_size=0.1, seed=42)
train_ds, val_ds = split["train"], split["test"]
```

**Đặc điểm `datasets` worth mentioning:**
- Backend **Apache Arrow** → zero-copy, memory-mapped, cache đĩa (không reload từ mạng lần 2).
- `map` chạy song song (`num_proc=4`), **cache fingerprint** theo hàm + tham số → thay đổi code thì cache invalid.
- Kết hợp được với **`datasets` + `DataCollator`** trong Trainer.

### 5.3. Data Collator — nối batch với padding động

```python
from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(tokenizer=tok)
# Pad theo batch hiện tại (dynamic padding) thay vì pad cố định max_length
# → tiết kiệm compute: batch dài ngắn khác nhau không bị pad tới max_length
```

Các collator khác: `DataCollatorForLanguageModeling` (MLM/CLM — tự tạo label = input, mask token được randomly thay), `DataCollatorForSeq2Seq` (label pad = -100).

### 5.4. Từ CSV/JSON local

```python
ds = load_dataset("csv", data_files={"train": "train.csv", "validation": "val.csv"})
# hoặc
ds = load_dataset("json", data_files="data.jsonl", field="items")
```

---

## 6. Trainer API — huấn luyện chuẩn hóa

`Trainer` trừu tượng vòng lặp huấn luyện: forward → loss → backward → optimizer step → eval → log → save. Nó dùng `accelerate` bên dưới nên tự động GPU/TPU, mixed precision, gradient accumulation, distributed.

### 6.1. `TrainingArguments` — cấu hình cốt lõi

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="outputs/distilbert-imdb",   # checkpoint + logs
    eval_strategy="epoch",                  # (transformers < 4.46: evaluation_strategy)
    save_strategy="epoch",
    learning_rate=2e-5,                     # giá trị kinh điển cho BERT-family
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,                      # regularization
    warmup_ratio=0.1,                       # linear warmup trước khi decay
    load_best_model_at_end=True,            # load checkpoint tốt nhất (theo metric)
    metric_for_best_model="accuracy",
    logging_steps=50,
    fp16=True,                              # mixed precision (cần GPU NVIDIA)
    report_to="none",                       # hoặc "tensorboard", "wandb"
    seed=42,
)
```

**Tham số phỏng vấn hay hỏi:**

| Tham số | Vai trò | Gợi ý |
|---|---|---|
| `learning_rate` | Tốc độ cập nhật trọng số | 2e-5 → 5e-5 cho BERT; 1e-4 cho training from scratch nhỏ |
| `warmup_ratio` / `warmup_steps` | LR tăng tuyến tính đầu training | 0.05–0.1 |
| `weight_decay` | L2 regularization qua optimizer | 0.01 |
| `gradient_accumulation_steps` | Tích lũy gradient qua N step → effective batch lớn mà không hết VRAM | effective_batch = batch × accum |
| `fp16` / `bf16` | Mixed precision | `bf16` ổn định hơn (A100/H100); `fp16` cần GradScaler |
| `logging_steps` | In log mỗi N steps | — |
| `save_total_limit` | Giữ tối đa N checkpoint | tránh đầy ổ đĩa |
| `dataloader_num_workers` | Worker nạp data song song | — |

### 6.2. `compute_metrics`

```python
import numpy as np
import evaluate

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)
```

`evaluate.load("accuracy")` tải metric script từ Hub; offline thì thay bằng hàm tính tay.

### 6.3. Gọi `Trainer`

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    processing_class=tokenizer,      # transformers mới; bản cũ: tokenizer=tokenizer
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

train_result = trainer.train()
print(train_result.metrics)

metrics = trainer.evaluate()
print(metrics)                      # {'eval_loss': ..., 'eval_accuracy': ...}

trainer.save_model("outputs/distilbert-imdb")
tokenizer.save_pretrained("outputs/distilbert-imdb")
```

**Khi nào dùng Trainer vs loop PyTorch thuần:**

| Dùng `Trainer` | Tự viết loop |
|---|---|
| Fine-tune chuẩn (classification, MLM, SFT cơ bản) | Custom training loop phức tạp (multi-stage, custom optimizers, GAN) |
| Cần checkpoint/eval/logging/PEFT tích hợp sẵn | Cần kiểm soát chi tiết từng step |
| Muốn code ngắn, dễ review | Debug sâu về gradient/loss |

---

## 7. Fine-tuning một model hoàn chỉnh

**Toàn bộ pipeline: dataset → tokenize → model → Trainer → evaluate → Hub.** Đây là demo theo đúng bài lab `14_finetune_distilbert_imdb.py` của AIBook (DistilBERT + IMDb + Trainer, backend PyTorch).

```python
"""Fine-tune DistilBERT trên IMDb — full pipeline."""
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate

MODEL = "distilbert/distilbert-base-uncased"
EPOCHS = 1
BATCH = 8

# 1. Data
raw = load_dataset("imdb")
# Chạy nhanh khi thử: raw["train"] = raw["train"].select(range(1000))

# 2. Tokenize
tok = AutoTokenizer.from_pretrained(MODEL)

def tokenize_fn(batch):
    return tok(batch["text"], truncation=True, max_length=256)

tokenized = raw.map(tokenize_fn, batched=True, remove_columns=["text"])

# 3. Model
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)

# 4. Metrics
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return metric.compute(predictions=np.argmax(logits, axis=-1), references=labels)

# 5. TrainingArguments + Trainer
training_args = TrainingArguments(
    output_dir="outputs/distilbert-imdb",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=50,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    processing_class=tok,
    data_collator=DataCollatorWithPadding(tok),
    compute_metrics=compute_metrics,
)

trainer.train()
print(trainer.evaluate())          # kỳ vọng accuracy ~0.92–0.94 với 1 epoch IMDb

# 6. Lưu local
trainer.save_model("outputs/distilbert-imdb")
tok.save_pretrained("outputs/distilbert-imdb")
```

**Sau khi train — inference từ checkpoint local:**

```python
from transformers import pipeline
clf = pipeline("sentiment-analysis", model="outputs/distilbert-imdb")
print(clf("The plot was predictable but the acting saved it."))
```

### 7.1. Quyết định quan trọng khi fine-tune

1. **Chọn base model:** nhỏ, phù hợp task (DistilBERT 66M cho classification; domain-specific như `vinai/phobert-base` cho tiếng Việt).
2. **Freeze backbone?** — với dataset rất nhỏ, freeze embeddings/layers đầu, chỉ train head (hoặc dùng **LoRA/PEFT**).
3. **Learning rate & epochs:** LR cao + epoch nhiều → catastrophic forgetting.
4. **Categorical labels:** cần `num_labels` đúng; label phải `int`.
5. **Class imbalance:** dùng weighted loss (`compute_loss` override) hoặc sampling.

### 7.2. Fine-tune với PEFT / LoRA (câu hỏi senior)

```python
# pip install peft
from peft import LoraConfig, get_peft_model

lora = LoraConfig(r=8, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05)
model = get_peft_model(model, lora)
model.print_trainable_parameters()   # chỉ ~0.1–1% tham số được train
```

**LoRA:** đóng băng weight gốc, thêm matrix A·B rank thấp; tiết kiệm VRAM, checkpoint nhỏ, nhiều task share một base.

---

## 8. Pushing to Hub — chia sẻ model & dataset

### 8.1. Push model + tokenizer

```python
# Đã login bằng huggingface-cli login (hoặc HF_TOKEN)
model.push_to_hub("your-username/distilbert-imdb-sentiment")
tokenizer.push_to_hub("your-username/distilbert-imdb-sentiment")

# Tên repo private:
model.push_to_hub("your-username/distilbert-imdb-sentiment", private=True)
```

Hoặc từ Trainer (nếu `args.push_to_hub=True`):

```python
training_args = TrainingArguments(
    output_dir="outputs/...",
    push_to_hub=True,
    hub_model_id="your-username/distilbert-imdb-sentiment",
    # ...
)
trainer.push_to_hub()          # push sau khi train
# trainer.train(resume_from_checkpoint=True) để resume
```

### 8.2. Push từ CLI / git

```bash
# Log in
huggingface-cli login

# Push cả thư mục chứa config.json, model.safetensors, tokenizer.json...
huggingface-cli upload your-username/distilbert-imdb-sentiment ./outputs/distilbert-imdb .

# Upload riêng lẻ
huggingface-cli upload your-username/distilbert-imdb-sentiment model.safetensors model.safetensors
```

Repo model chuẩn chứa: `config.json`, `model.safetensors` (hoặc `pytorch_model.bin`), `tokenizer.json` / `tokenizer_config.json`, `special_tokens_map.json`, `README.md` (model card).

### 8.3. Push dataset

```python
from datasets import load_dataset

ds = load_dataset("csv", data_files="my_data.csv")
ds.push_to_hub("your-username/my-custom-dataset")
```

### 8.4. Pull & versioning

```python
from transformers import AutoModelForCausalLM

# Tải bản mới nhất
model = AutoModelForCausalLM.from_pretrained("your-username/my-model")

# Pin theo revision (commit hash / tag / branch) — reproducibility
model = AutoModelForCausalLM.from_pretrained("your-username/my-model", revision="v1.0")
```

**Hub cũng có:** model card (README with YAML tags `pipeline_tag`, `license`, `datasets`), discussion, inference widgets, Spaces (demo Gradio/Streamlit), private orgs + token scopes.

**Lưu ý bảo mật:** không commit `HF_TOKEN` vào Git; dùng env var hoặc `huggingface-cli login` (lưu ở `~/.cache/huggingface/token`, đã gitignore mặc định).

---

## 9. Câu hỏi phỏng vấn thường gặp

### Q1. Sự khác nhau giữa `pipeline` và `AutoModel`?
**Đáp:** `pipeline` là wrapper level cao: tự chọn tokenizer/model theo task, xử lý preprocessing/postprocessing, batching — nhanh để deploy inference. `AutoTokenizer` + `AutoModelFor*` cho kiểm soát chi tiết (custom forward, hidden states, gradient, training). Một số model chỉ có weight cho 1 framework — kiểm tra model card.

### Q2. `Trainer` làm gì bên dưới? Dùng library nào?
**Đáp:** `Trainer` bao bọc vòng lặp train/eval/predict: `compute_loss` → backward (qua `accelerate`) → optimizer step (AdamW) → scheduler (linear/cosine với warmup) → logging, checkpointing, eval theo schedule, best-model tracking qua `load_best_model_at_end`. Backend phân tán/precision do **`accelerate`** đảm nhiệm (DDP, FSDP, DeepSpeed, fp16/bf16).

### Q3. `datasets` nhanh vì sao? `map` hoạt động thế nào?
**Đáp:** Dữ liệu lưu dạng **Apache Arrow** columnar, memory-mapped → truy cập zero-copy, không cần load toàn bộ vào Python objects. `map` chạy theo **batch** (nếu `batched=True`), song song nhiều process, và **cache kết quả theo fingerprint** của hàm + dataset — lần 2 chỉ đọc cache.

### Q4. Dynamic padding vs padding cố định?
**Đáp:** `DataCollatorWithPadding` pad tới **dài nhất trong batch** hiện tại; padding cố định pad mọi sample tới `max_length`. Dynamic padding tiết kiệm compute/memory đáng kể vì trung bình batch ngắn hơn `max_length`. Khi inference 1 sample thì không cần pad nhiều.

### Q5. Fine-tune cần bao nhiêu dữ liệu?
**Đáp:** Tùy nhiệm vụ: vài trăm–nghìn mẫu thường đủ cho classification với pretrained backbone (IMDb 25k cho accuracy ~0.93). Với LLM, từ vài nghìn–chục nghìn instruction examples; dataset nhỏ → cân nhắc LoRA, freeze backbone, tăng regularization, tránh overfit (theo dõi train/val loss).

### Q6. Cách chọn learning rate & batch size?
**Đáp:** BERT-family: LR 2e-5, batch 16–32, warmup 10%, weight_decay 0.01 là starting point chuẩn. VRAM không đủ → giảm batch + tăng `gradient_accumulation_steps` để giữ effective batch; `fp16`/`bf16` giảm ~½ memory.

### Q7. Làm sao reproducible?
**Đáp:** `seed=42` trong `TrainingArguments`; pin model `revision=`; ghi `transformers/torch/datasets` versions; lưu `training_args.to_json_string()`; disable nondeterminism nếu cần strict (`torch.use_deterministic_algorithms(True)` — có thể chậm hơn).

### Q8. Push Hub cần chú ý gì về security?
**Đáp:** Token qua env/CLI, không hardcode; kiểm tra model card/license trước khi dùng model bên ngoài; repo private cho dữ liệu nhạy cảm; Hub scan phần mềm độc hại (`scan_results`) nhưng vẫn phải review nguồn weight.

### Q9. `token_type_ids` là gì? Model nào dùng?
**Đáp:** Đánh dấu segment (câu A = 0, câu B = 1) cho NSP của BERT; RoBERTa dùng token_type_ids; GPT-2/Llama không dùng (causal LM một chuỗi). Khi tokenize, cần đúng key mà model expects — `model(**inputs)` tự bỏ qua key thừa nhưng thiếu key có thể sai shape.

### Q10. Khi nào dùng LoRA thay vì full fine-tune?
**Đáp:** Base lớn (≥ vài trăm triệu tham số), GPU hạn chế, nhiều task share base, hay đảo ngược (merge adapter về base). Full fine-tune cho model nhỏ + data lớn + cần tối đa performance. LoRA r=8–64 thường đủ; `target_modules` chọn attention projections (`q_proj`, `v_proj`).

### Q11. Khác biệt `save_pretrained` và `push_to_hub`?
**Đáp:** `save_pretrained(dir)` ghi local: `config.json`, weight (`model.safetensors`), tokenizer files. `push_to_hub(repo_id)` upload cùng bộ file lên Hub (commit versioned). Có thể `save_pretrained` rồi `huggingface-cli upload` — về bản chất Hub là git-lfs store.

### Q12. Xử lý sequence dài vượt `max_position_embeddings`?
**Đáp:** BERT 512 token, GPT-2 1024... Vượt sẽ lỗi hoặc truncate. Giải pháp: truncate chủ động (giữ đầu/cuối tùy task), sliding window cho document dài, hoặc model hỗ trợ RoPE/context extension (Longformer, Llama với rope scaling...).

---

## 10. Bảng lỗi thường gặp (red flags)

| Lỗi | Nguyên nhân & cách sửa |
|---|---|
| `token_type_ids` / key unexpected | Model config không nhận key đó — chỉ pass `input_ids`, `attention_mask` (hoặc filter key theo signature của `model.forward`) |
| Padding side sai | Causal LM thường `padding_side="left"` khi generate; encoder thường right. Đặt `tok.padding_side = ...` |
| `pad_token_id is None` với GPT-2 | `tok.pad_token = tok.eos_token` trước khi generate |
| Loss = 0 ngay từ đầu với LM | Label không được mask đúng — dùng `DataCollatorForLanguageModeling` (labels = inputs, phần mask/pad → -100) |
| Accuracy ~ random sau train | `num_labels` sai, label không aligned, LR quá lớn, hoặc `remove_columns` làm mất label |
| OOM khi train | Giảm batch, tăng `gradient_accumulation_steps`, bật `fp16/bf16`, `gradient_checkpointing=True`, giảm `max_length` |
| Load model chậm/lỗi mạng | Dùng cache `~/.cache/huggingface`; set `HF_HUB_OFFLINE=1` khi đã cache; pin `revision` |
| `evaluation_strategy` TypeError | Transformers ≥ 4.46 đổi tên thành `eval_strategy`; bản cũ ngược lại |
| Kết quả lệch giữa train & inference | Quên `model.eval()` + `torch.no_grad()`; hoặc tokenize khác `truncation/max_length` |

---

## 11. Tham chiếu bài học AIBook

| Chủ đề trong guide này | Bài / file AIBook |
|---|---|
| `pipeline` sentiment, fill-mask, text-generation; tokenizer/model load explicit | `chapter16_nlp_rnns_attention_code/13_huggingface_transformers_pipeline.py` (lesson HF API) |
| Fine-tune DistilBERT + IMDb + `Trainer` (mẫu hoàn chỉnh Section 7) | `chapter16_nlp_rnns_attention_code/14_finetune_distilbert_imdb.py` |
| Sentiment qua HF pipeline từ sớm | `chapter16_nlp_rnns_attention_code/04_imdb_sentiment_hf_pipeline.py` |
| Attention, Transformer components, positional encoding (nền cho Q1/Q12) | `chapter16_nlp_rnns_attention_code/07_attention_mechanisms_numpy.py`, `08_transformer_components_and_positional_encoding.py` |
| BERT MLM `fill-mask` (nền Section 3) | `chapter16_nlp_rnns_attention_code/12_bert_mlm_fill_mask.py` |
| CLIP / vision transformer (Auto classes đa modal) | `chapter16_nlp_rnns_attention_code/15_vision_transformer_fashion_mnist.py`, `16_clip_image_text_search.py` |
| Mini-GPT, beam search (generation params) | `chapter16_nlp_rnns_attention_code/11_mini_gpt_causal_language_model.py`, `10_beam_search_decoder.py` |
| Tokens & embeddings (nền Section 4) | `handsonllm/chapter2_llm_complete` — *Tokens and Embeddings* |
| Text classification — fine-tuning representation models | `handsonllm/chapter4_llm_complete`, `handsonllm/chapter11_llm_complete` |
| Fine-tuning generation models (SFT) | `handsonllm/chapter12_llm_complete` |
| Series câu hỏi phỏng vấn AI Engineer (116 câu, cấu trúc scenario) | `ai_engineer_interview/` — đặc biệt `04_llm_rag.md`, `06_mlops.md` |

---

## Checklist ôn tập nhanh trước phỏng vấn

- [ ] Viết được 1 đoạn code `pipeline` cho sentiment + text-generation từ memory
- [ ] Giải thích được flow: `load_dataset` → `map(tokenize)` → `AutoModelForSequenceClassification` → `Trainer.train()` → `evaluate`
- [ ] Nêu được 5 tham số `TrainingArguments` quan trọng và giá trị nên dùng
- [ ] Phân biệt `pipeline` vs `Auto*` vs `Trainer` — dùng khi nào
- [ ] Giải thích Arrow cache của `datasets`, dynamic padding của `DataCollatorWithPadding`
- [ ] Push model lên Hub bằng `push_to_hub` và bằng `huggingface-cli upload`
- [ ] Trả lời được Q1–Q12 ở Section 9
- [ ] Nêu 3+ lỗi thường gặp từ Section 10 kèm cách fix

---

*Tài liệu phục vụ ôn phỏng vấn — dựa trên API ổn định của `transformers`/`datasets`/`huggingface_hub`. Kiểm tra docs phiên bản đang cài trước khi chạy code vào production.*
