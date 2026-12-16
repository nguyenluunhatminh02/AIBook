# Fine-tuning Strategy Benchmark

## Overview

Xây dựng leaderboard so sánh **6 strategy fine-tuning** trên cùng một dataset, cùng một split đóng băng, cùng một hàm metric — để trả lời câu hỏi thực tế: *“Với dữ liệu ít mẫu và card 4GB, tôi nên chọn strategy nào?”*

| Track | Strategy |
|---|---|
| Encoder | `full-FT`, `freeze`, `head-only` |
| Few-shot | `SetFit` |
| Generative | `SFT-QLoRA` (4-bit), `DPO` (post-SFT) |

**Nguyên tắc bất di bất dịch (đúc từ mọi review):**
1. **1 file split duy nhất** (`data/SPLITS.md` + checksum + `data_hash` tag) — mọi strategy đọc đúng file này, không bao giờ regenerate giữa chừng.
2. **1 hàm metric duy nhất** (`eval/common_eval.py`) cho mọi strategy.
3. **Mọi số trong report trace về MLflow run_id** — mean±std qua 3 seeds, không bao giờ trích 1 con số đơn lẻ.
4. **Số đảo thứ tự phải viết investigation log, không được im lặng.**
5. **Cấm trộn số “offline mechanics”** (TF-IDF/synthetic từ `CHAPTER11_RESULTS.md`) vào leaderboard.

**Quyết định đã chốt (từ review, bỏ mọi chữ “hoặc”):**
- **Dataset:** Rotten Tomatoes (~8.5k train, ~20MB) — khớp scaffold `finetune_rotten_tomatoes.py` và số sách (full F1 ≈0.85, head ≈0.63, SetFit ≈0.84).
- **Encoder:** `distilbert-base-uncased` (~66M tham số) — nhẹ, nhanh cho 36+ run trên card 4GB. *(`bert-base-cased` là phương án dự phòng nếu muốn khớp ngay scaffold — khi đó sửa tiêu chí tham số về ≈110M.)*
- **Budget grid chung:** `{8, 16, 32, 128, full}` (thêm **16** vào M1 để M2 chạy được; 128 là stretch).
- **Budget chung cross-track (M5):** **32-shot** — 6 strategy đều phải có ≥3 seeds ở ô này (hoặc ghi rõ “1 seed (budget constraint)” cho DPO).
- **Generative track:** `label_budget ∈ {32, full}`, dùng đúng few-shot subsets từ `prepare_data.py`; DPO kế thừa `label_budget` của SFT base.
- **Tổng ước tính thực tế:** **18–25 ngày / ~90–130 giờ** (bao gồm ~16–24h đọc sách), có buffer 20–30% cho M1/M3/M4.

---

## Milestones

### Milestone 0: Gate Zero — driver, disk, venv, version spike (mới)
**Goal:** Không đụng code strategy nào cho đến khi 4 cổng sau pass. Đây là cổng chặn toàn bộ dự án (ENV-0 nghiêm trọng hơn plan gốc tưởng: `nvidia-smi` đang fail ở tầng driver, không phải chỉ thiếu torch wheel).

**Deliverables:**
- Script `smoke_gpu.py` in 1 dòng máy-readable: `PASS|FAIL | Quadro T1200 | X GB free (torch) / Y GB (nvidia-smi) | disk Z GB | offline OK`
- Checklist 4 cổng, mỗi cổng có lệnh cụ thể:
  1. **Driver:** `nvidia-smi` in ra Quadro T1200 + `/proc/driver/nvidia/version` tồn tại → nếu fail: cài/reinstall driver (apt/ubuntu-drivers), ghi driver version; timebox **nửa ngày**, quá timebox → kích hoạt nhánh dự phòng (xem Pitfalls).
  2. **Disk:** `df -h` yêu cầu **≥15GB free** (hiện chỉ ~12GB/98% đầy — phải dọn trước: prune HF cache không dùng, zip cũ).
  3. **Venv:** tạo `.venv-benchmark` riêng, KHÔNG cài chồng env system (env system đang dùng cho các chapter khác).
  4. **Version spike (2–3h):** cài `trl + setfit + bitsandbytes + mlflow` vào venv, smoke import + 10-line forward trên `transformers 5.16.1` hiện có. **Quyết định 1 dòng:** nếu fail → downgrade `transformers==4.57.x` (minor 4.x mới nhất chạy được) cho TẤT CẢ, ghi lý do vào header `requirements/benchmark.txt`. Không bao giờ để 2 major versions song song.
- Cài torch CUDA wheel khớp driver (cu118/cu121), verify `torch.cuda.get_device_name() == 'Quadro T1200'`.
- Cache offline 1 lần: Rotten Tomatoes + DistilBERT + Qwen2.5-0.5B (M3) → bật `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1`, **test thật bằng cách ngắt mạng**, reload <5s.

**Success Criteria:**
- `smoke_gpu.py` in `PASS` (driver OK, torch CUDA OK, disk ≥15GB, offline load OK sau khi ngắt mạng thật).
- `torch.cuda.get_device_name()` = “Quadro T1200”; total_memory ≈4GB được ghi làm run tag.
- Header `requirements/benchmark.txt` ghi rõ version decision rule + bộ version đã smoke-pass (exact pins, không `>=` lỏng).
- Qwen2.5-0.5B đã cache + 4-bit load smoke 1 dòng chạy pass (phát hiện lỗi bnb/transformers NGAY, không đợi M3).

**Time:** 0.5–1 ngày (4–8h; nếu phải cài driver: +0.5–1 ngày, nằm ngoài ước tính này).

**Resources:**
- Quadro T1200 4GB + driver CUDA; pip index wheel cu118/cu121 khớp driver.
- ~6GB disk: torch CUDA wheel (~2.5GB), Qwen (~1GB), DistilBERT (~0.3GB), Rotten Tomatoes (~20MB), còn lại cho mlruns/adapters.
- Packages smoke-test rồi pin: `torch(CUDA), transformers, peft, trl, setfit, bitsandbytes, mlflow, datasets, sentence-transformers, scikit-learn, pandas, matplotlib, PyYAML, pytest`.

**Pitfalls to Avoid:**
- **ENV-0 sâu hơn “cài torch wheel”:** `nvidia-smi` đang fail (“couldn't communicate with the NVIDIA driver”) — cài wheel không sửa được driver. Phải verify driver TRƯỚC.
- **Không venv** → cài torch CUDA + downgrade transformers phá env system đang dùng cho chapter khác.
- **Disk 98% đầy (12GB free)** → download dở dang ENOSPC. Bắt buộc check ≥15GB.
- **transformers 5.16.1 đã cài, trl/setfit chưa** → để “pin sau” mà không có spike sẽ giết lịch M3/M4.
- Quên cache model (chỉ cache dataset) → M3 fail offline giữa chừng.

**Demo:** `python smoke_gpu.py` → 1 dòng `PASS | Quadro T1200 | 3.9 GB free | disk 21 GB | offline OK`. **Không pass thì không viết strategy nào.**

---

### Milestone 1: Nền tảng — split chung, eval chung, MLflow schema, encoder baselines
**Goal:** Dựng “xương sống” công bằng của benchmark: 1 split đóng băng, 1 hàm metric, 1 wrapper MLflow, 3 strategy encoder chạy qua 1 entrypoint duy nhất.

**Deliverables:**
- `requirements/benchmark.txt`: ≥12 package exact-pin (thêm pytest), header chứa version decision rule + driver/CUDA note.
- `scripts/fetch_data.py` + `data/raw` cache; **`data/SPLITS.md`**: stratified train/val/test seed 42 + few-shot subsets **`{8, 16, 32, 128}`/class** (bao gồm 16!) lưu parquet + **sha256 checksum từng file** + `data_hash` (sha256 gộp) — MỌI strategy sau này đọc đúng file này.
- `prepare_data.py`: sinh subsets seed-pinned; **kèm protocol eval viết trong docstring:** *“model selection/early-stop trên val; test evaluate đúng 1 lần cuối run; few-shot support chỉ lấy từ train”*.
- `eval/common_eval.py`: 1 hàm metric duy nhất — accuracy, macro-F1, **peak VRAM đo cả `max_memory_allocated` và `max_memory_reserved` (lấy max làm official)**, wall-time (median N=50 sau 10 warmup, `torch.cuda.synchronize()`), trainable params, latency batch=1. Kèm `torch.cuda.reset_peak_memory_stats()` đầu run.
- `tracking/mlflow_run.py`: `run()` wrapper log params (lr, batch, epochs, max_len, freeze_layers, lora_r…) + metrics + artifacts + **tags bắt buộc: `strategy, dataset, label_budget, seed, data_hash, status`** (+ `env_hash` versions). Set `status=failed/aborted` khi crash — không bao giờ để run lỗi thành finished.
- `seeds.py`: `set_all_seeds()` — random/numpy/torch/cuda + `cudnn.deterministic=True, benchmark=False` + `torch.use_deterministic_algorithms(warn_only=True)` + DataLoader generator/worker_init_fn.
- `strategies/full_ft.py`, `strategies/head.py`, `strategies/freeze.py` — cùng 1 entrypoint. **Không copy nguyên xi scaffold:** port freeze helper sang attribute discovery (DistilBERT: `model.distilbert.transformer.layer[:N]`), tách eval_dataset=val khi train (scaffold gốc eval trên test = leakage), batch 8/seq 128 (không batch 16), param group riêng: **head lr ≈1e-3, backbone lr ≤2e-5 (full) / 1e-5 (freeze)**. Pin `freeze N=4/6 layer` DistilBERT vào config.
- `configs/hparams.yaml`: single-source-of-truth cho mọi HP (mọi strategy đọc từ đây).
- `tests/` + pytest: `test_split_checksum.py`, `test_fewshot_hygiene.py` (support∩val∩test=∅), `test_smoke_imports.py`, `test_freeze_params.py` (thứ tự params full > freeze > head). `pytest -q` = 1 phần của gate.
- Baselines tầm thường qua đúng common_eval + MLflow: `strategy=majority`, `strategy=tfidf` (1–2h, cho “đường ngang” mọi biểu đồ).
- **Run matrix chính thức:** 3 strategies × 3 seeds `{42,43,44}` × budgets `{8,16,32,full}` = **36 run bắt buộc** (128 là stretch). Gate milestone = **9 run tại budget full** xong trước; 27 run few-shot chạy tiếp trong M1 (cần cho chart M2/M5).
- Notebook M1 tiếng Việt “vì sao”: tại sao full ≥ freeze ≥ head (ở budget full), giải thích trainable params từng mode, mapping **ML Ch3 (regularization/lr) + Ch10–11 (transfer learning, catastrophic forgetting)** — câu hỏi Socratic.
- `smoke_gpu.py` + smoke import mọi module + `scripts/chart_m1.py` (MLflow → `results/m1_encoder_chart.png`).

**Success Criteria:**
- `pytest -q` green; `smoke_gpu.py` PASS.
- Dataset load được offline sau ngắt mạng thật; reload <5s; checksum khớp `SPLITS.md`.
- **9 run encoder tại budget full hoàn thành**, peak VRAM logged < **3.5GB** (official), không OOM.
- **36 run tổng** (3×3×4 budget) hoàn thành cho M2/M5; mỗi run có đủ tags + `data_hash`.
- Thứ tự accuracy **full ≥ freeze ≥ head ở budget full**; tại budget 8/16 ghi thực tế — **nếu đảo → investigation log** (template sẵn trong repo: symptom, metric, giả thuyết, experiment, kết luận), không được im lặng.
- Trainable params đúng và trace được: **full ≈66M (DistilBERT) > freeze trung gian > head ≈0.59M** (với pre_classifier; nếu linear-only head thì ≈1.5k — ghi rõ design nào). In `sum(p.numel() for p in model.parameters() if p.requires_grad)` làm baseline đối chiếu.
- Cùng seed chạy lại: delta **≤1 điểm macro-F1 ở budget full** (với deterministic flags bật); ở 8-shot delta ≤2–3 điểm được chấp nhận nếu có ghi chú nondeterminism.
- MLflow UI mở được, ≥9 run finished hiển thị với params/metrics/artifacts (confusion matrix PNG); 1 chart render được từ MLflow.
- Test-split hygiene: unit test assert Trainer không bao giờ dùng test làm `eval_dataset`.

**Time:** 5–7 ngày (35–45 giờ, gồm ~6–8h đọc ML Ch3/10–11 song song — đọc không chặn code nhưng chặn notebook).

**Resources:**
- GPU đã pass M0; `.venv-benchmark` đã pin.
- `distilbert-base-uncased` + Rotten Tomatoes (đã cache M0).
- Scaffold tham khảo (KHÔNG copy nguyên): `handsonllm/chapter11_llm_complete/scripts/finetune_rotten_tomatoes.py` (đã có 3 mode full/head/freeze — nhưng hard-code `model.bert`, eval trên test, batch 16: phải port).
- Đọc: ML Ch3, Ch10–11 (Hands-On ML 3rd) — 6–8h, song song.

**Pitfalls to Avoid:**
- **Quên thêm 16-shot vào subsets** → M2 chết. Grid phải là `{8,16,32,128}` ngay từ đầu, checksum đóng băng.
- **110M là số của BERT-base** — DistilBERT ≈66M. Tiêu chí cứng “110M” sẽ fail sai chỗ; phải derive từ model thật.
- Scaffold hard-code `model.bert` → crash trên DistilBERT; scaffold eval trên test → leakage; scaffold batch 16 → OOM. **Adapt, đừng copy.**
- Head random-init lr ~1e-3 khác backbone ~2e-5 → param group riêng; full-FT lr 5e-5 trên 8-shot → catastrophic forgetting (giữ ≤2e-5 ở budget nhỏ, log train loss, early stopping trên val).
- `model.eval()` + padding side sai khi trích frozen embeddings.
- Quên `data_hash` tag ngay từ M1 → M5 validator loại sạch encoder track.
- Quên `reset_peak_memory_stats()` → peak VRAM leak giữa các run trong 1 process.
- Determinism criterion thiếu mechanism → flaky; phải có `seeds.py`.
- Ước tính 4–6 ngày cho M0+M1 là lạc quan — đã nâng lên 5–7 ngày + M0 tách riêng.

**Demo (2 giai đoạn):**
- **Ngày 1 (sau M0):** `smoke_gpu.py` PASS + chạy **1 run head-only@8-shot** → thấy 1 dòng trong MLflow UI (chống nản trước khối 36 run).
- **Cuối M1:** 9 run full-budget xong → `python scripts/chart_m1.py` render `results/m1_encoder_chart.png` (macro-F1 vs budget, 3 đường) + mở MLflow UI hover run_id. Screenshot làm gate sang M2.

---

### Milestone 2: SetFit few-shot + biểu đồ budget-matched
**Goal:** Thêm strategy thứ 4 (SetFit) vào đúng khung M1, so sánh budget-matched公平 trên CÙNG test split.

**Deliverables:**
- `strategies/setfit.py`: SetFitModel (sentence-transformers body + logistic head), sweep n-shot `{8, 16, 32}` **đọc đúng few-shot subsets parquet của M1** (không tự sample lại), chỉ từ train. Log body-FT time tách head time. Cài + pin `setfit` + `sentence-transformers` (smoke-test trước, thêm vào benchmark.txt).
- **Chạy bổ sung encoder@16 nếu chưa có:** M1 đã có grid `{8,16,32,full}` nên `full-FT@16` + `head@16` (3 seeds) đã tồn tại — chỉ cần verify. Nếu thiếu → chạy 6 run này, cộng 2–3h vào M2.
- Bảng budget-matched: strategy × n-shot → accuracy/macro-F1 mean±std (3 seeds) + train_time + peak VRAM.
- Unit test few-shot hygiene đã có từ M1; thêm test: SetFit support chỉ đọc file parquet đã checksum.
- Cập nhật fragment leaderboard (CSV/HTML) với `strategy=setfit`.
- Notebook M2 “vì sao”: biểu đồ accuracy-vs-n-shot (SetFit, head, full-FT) + phân tích “SetFit thắng/thua khi nào” — mapping **LLM Ch4 paradigms (fine-tuning paradigms)**; đối chiếu F1 16-shot với số sách ≈0.84 **và** với baseline TF-IDF few-shot (đã có từ M1). **TUYỆT ĐỐI không trộn số offline mechanics vào leaderboard.**
- Bổ sung 2 dòng baseline (majority, TF-IDF) vào chart nếu chưa có.

**Success Criteria:**
- SetFit 16-shot F1 trong **0.75–0.87** (sách ≈0.84 trên Rotten Tomatoes — nếu lệch >5 điểm phải investigation log, không được ngậm; ghi rõ dataset/split khác sách thì số sách chỉ là context).
- SetFit 8-shot: **|F1_SetFit@8 − F1_fullFT@8| ≤ 5 điểm** (mean±std 3 seeds); nếu thua >5 điểm → notebook giải thích (embedding-FT vs LM-FT).
- SetFit 16-shot train <5 phút; body-FT vs head time tách biệt trong MLflow.
- 3 seeds × 3 n-shot = **9 run SetFit** hoàn thành, peak VRAM <3.5GB.
- Support∩test = ∅ assertion pass; mọi row trace được về run_id.
- Chart accuracy-vs-n-shot render được từ MLflow, appended vào chart M1 (4 đường: SetFit, full, freeze, head).

**Time:** 3–4 ngày (14–18 giờ, gồm ~4–6h đọc LLM Ch4 + 2–3h chạy encoder@16 nếu thiếu).

**Resources:**
- `setfit` + `sentence-transformers` (cài + pin ở M2); body `all-MiniLM-L6-v2` (hoặc all-mpnet — reuse/extend cache M0).
- Few-shot subsets `{8,16,32}` đã có từ M1; MLflow, matplotlib.
- Đọc LLM Ch4 (4–6h song song, không chặn code nếu dùng API có sẵn).

**Pitfalls to Avoid:**
- Eval trên support set 8–16 mẫu → accuracy ảo; luôn eval trên test split đóng băng M1.
- SetFit contrastive pair nổ bộ nhớ 4GB → cap num_iterations/số pair, body epochs 1–2.
- Trộn số offline mechanics (TF-IDF/synthetic từ chapter11) vào leaderboard — lỗi đã xảy ra, cấm.
- Body và head lr khác nhau — lr riêng 2 phase; quên stratify few-shot sample.
- Kết luận “SetFit thắng” từ 1 seed — phải mean±std 3 seeds.
- Claim few-shot superiority với test set khác M1 → vô hiệu so sánh.

**Demo (<15 phút):**
1. **Stopwatch race:** SetFit 16-shot train + predict <5 phút, đối chiếu wall-time full-FT đã ghi trong MLflow.
2. Panel qualitative 10 prediction 8-shot (5 đúng/5 sai): SetFit vs head-only — kể được câu chuyện few-shot.
3. Chart “SetFit 16-shot vs TF-IDF few-shot vs full-FT F1” đối chiếu số sách LLM Ch4 — khoảnh khắc “tái tạo được số sách”.

---

### Milestone 3: SFT-QLoRA 4-bit trên causal LM 0.5–1.1B
**Goal:** Mở track generative nhưng vẫn CÙNG leaderboard, bằng cách đánh giá bằng log-likelihood của label string (không parse free-form) để metric so sánh được với classifier head.

**Deliverables:**
- `strategies/sft_qlora.py`: Qwen2.5-0.5B-Instruct (fallback TinyLlama-1.1B) + `BitsAndBytesConfig(load_in_4bit, nf4, double_quant, compute_dtype=float16)` (**T1200 SM7.5 KHÔNG có bf16**) + `LoraConfig(r=16, alpha=32, target_modules all-linear)` + `prepare_model_for_kbit_training` + TRL SFTTrainer: batch 1–2, grad-accum 4–8, gradient_checkpointing, max_length ≤512, **response-only masking labels=-100 trên prompt**, `pad_token=eos_token`, fp16 + GradScaler.
- **Budget:** `label_budget ∈ {32, full}` dùng đúng subsets M1; **tags bắt buộc giống encoder** (+ `track=generative`).
- `eval/generative_scorer.py`: label-token log-likelihood scoring (log both sum-logprob và length-normalized mean; argmax + tie-break theo thứ tự label) + unit test **≥10 adversarial strings** (`'positive.'`, `'The answer is positive'`, `'Đáp án: positive'`, shared-prefix labels…).
- **Day-1 gate:** 4-bit load + forward 1 batch smoke (đã làm ở M0 — chạy lại trước trainer) + **10-step smoke** đo seconds/step + peak VRAM.
- OOM guard: assert peak VRAM <3.5GB; adapter-only save (`peft save_pretrained` + manifest base model id + bnb config), adapter <50MB; `adapter_load_test.py` (load lại + 1 forward, assert shape).
- Notebook M3: giải thích QLoRA/4-bit/PEFT tiếng Việt (mapping **LLM Ch4 SFT, Ch11 LoRA/PEFT, Ch12 quantization**) + khoảng cách metric trung thực so với encoder track cùng budget (32/full).
- MLflow: 3 seeds × {32, full}, log train/eval loss, peak VRAM, wall-time, trainable-params ratio, versions tag.
- Scaffold tham khảo: `handsonllm/chapter12_llm_complete/scripts/08_optional_qlora_sft.py` + `notebooks/04_quantization_and_qlora.ipynb` (lưu ý: scaffold dùng r=64, chưa từng chạy GPU — fork và document, đừng copy mặc định).

**Success Criteria:**
- 10-step smoke pass: peak VRAM <3.5GB, không OOM; 4-bit load test chạy TRƯỚC trainer (đã pass ở M0).
- **Loss giảm ≥30% từ step 0 → sau epoch 1** (relative là criterion chính; absolute <0.6 chỉ là monitoring vì phụ thuộc template/tokenization).
- Test macro-F1 được log với **con số gap cụ thể** so với encoder@ cùng budget: gap >10 điểm → bắt buộc investigation log; mọi trường hợp đều ghi sign + magnitude + run_ids (không che).
- ≥10 prediction qua unified scorer parse-success 100% (và log accuracy riêng).
- Trainable params <2% total (in ratio, r=16 → ~0.4–2%); adapter save <50MB, load lại được.
- Peak VRAM <3.5GB mọi run; wall-time log; 3 seeds × 2 budgets = 6 run finished.
- Parser/scorer unit test pass 100% trên adversarial strings (`pytest -q` green).

**Time:** 4–7 ngày (20–30 giờ — chủ yếu debug bitsandbytes/trl lần đầu trên 4GB + transformers 5.x/4.x; M0 đã smoke 4-bit nên giảm rủi ro).

**Resources:**
- `trl`, `bitsandbytes` (cài + smoke + pin ở M3); `peft` đã có.
- Qwen2.5-0.5B-Instruct (~1GB, đã cache ở M0); fallback TinyLlama-1.1B-Chat.
- Đọc LLM Ch4/11/12 song song (~6–8h); scaffold chapter12 đã có.
- Grad-accum + gradient checkpointing; fp16 (không bf16 trên Turing).

**Pitfalls to Avoid:**
- **bf16 trên SM7.5 không có phần cứng** → fp16 + GradScaler, `compute_dtype=torch.float16`.
- OOM từ dual logits + batch lớn → batch 1–2 + grad-accum; max_length quá lớn.
- Quên `pad_token = eos_token`; SFT loss trên prompt+pad → phải response-only masking.
- Chat template sai / model trả lời prose → parser metric=0 giống bug training → validate parse trên 20 sample trước.
- Chỉ train LoRA trên q/v thay vì all-linear → lệch kết quả QLoRA paper; adapter lr quá thấp (copy full-FT recipe).
- Claim QLoRA thắng accuracy — thường đánh đổi accuracy lấy tính tổng quát; ghi gap trung thực.
- `save_pretrained` trên model 4-bit thất bại → chỉ save adapter-only + manifest.
- Chưa định nghĩa budget chung → M5 không join được; phải tag `label_budget ∈ {32, full}` ngay từ M3.
- Criterion “loss <0.6” brittle → dùng relative ≥30% làm chính.

**Demo (trước khi train full — chứng minh QLoRA chạy được trên 4GB):**
- Sau **100 bước đầu:** in 3 sample prediction `input → Label: X` qua unified scorer + `torch.cuda.max_memory_allocated()/1e9 = '2.9GB / 4GB'` + chart loss 2 điểm (step 0 vs 100) render PNG ngay. Đây là động lực sang M4.

---

### Milestone 4: DPO trên adapter SFT-QLoRA với ref-model tiết kiệm VRAM
**Goal:** Preference alignment khởi tạo từ checkpoint adapter M3 (KHÔNG train từ base thô), đánh giá 2 trục: rewards/margins + test macro-F1 trên CÙNG test split M1.

**Deliverables:**
- `strategies/dpo.py`: DPOTrainer **từ M3 adapter**, beta≈0.1, **lr adapter ~1e-5** (KHÔNG dùng lr 1e-4 của SFT), max_length ≤256–512, batch 1 + grad-accum, `precompute_ref_log_probs=True` **hoặc** PEFT ref = base 4-bit + tắt adapter (tránh 2 model trong VRAM), log rewards/margins + rewards/accuracies. Tag `label_budget` kế thừa từ SFT base + `stage=dpo`.
- `scripts/make_prefs.py`: preference pairs offline từ **train split** (prompt = input, chosen = `'Label: X'` đúng, rejected = label sai/đảo) + **chia train→train_pref/val_pref (90/10, seed 42)**; filter: non-identical **sau tokenization AND sau max_length truncation** (thất bại thực = truncation làm identical); **≥1000 cặp usable** (floor); quality report 5 cặp mẫu eyeball → lưu làm artifact MLflow.
- Assertion unit test: `chosen≠rejected` sau tokenization; demo teaching pitfall: assertion fail trên batch cố tình hỏng rồi pass sau fix.
- Đánh giá 2 trục: (1) rewards/accuracies + rewards/margins từ MLflow, win-rate trên **val_pref** (không đụng test); (2) test macro-F1 trên cùng test split M1 (protocol không đổi) + secondary: margin trên ~50 held-out test prompts (chống saturate).
- Fallback nếu OOM: ORPO/SimPO (bỏ ref model) — ghi rõ variant trong report.
- Notebook M4: giải thích preference optimization / tại sao ref model phải đóng băng (tiếng Việt, mapping **LLM Ch4 preference tuning sau SFT**).

**Success Criteria:**
- DPO hoàn thành không OOM; peak VRAM <3.5GB.
- rewards/accuracies >0.6 **là logged metric kèm interpretation guide** (nếu ~0.5 sau N steps → ghi “preference-task too thin — đó là finding, không phải fail”); rewards/margins tăng dương, loss giảm ≥30% đầu→cuối.
- Test macro-F1: báo cáo delta vs SFT-QLoRA baseline **bắt buộc** (kể cả khi thấp hơn — phân tích tại sao, không che). Không đặt “≥ SFT” làm gate cứng (alignment ≠ accuracy).
- Wall-clock DPO ≤2× wall-clock SFT; adapter save/load round-trip hoạt động.
- Preference quality report: ≥1000 cặp, 5 cặp eyeball artifact, edit-distance distribution.
- 3 seeds; mọi số trace về run_id MLflow.

**Time:** 4–6 ngày (16–24 giờ — debug VRAM/trl API trên 4GB; có M0 smoke + M3 adapter nên giảm rủi ro).

**Resources:**
- M3 checkpoint adapter + TRL DPOTrainer (đã pin); preference pairs sinh từ train (không download).
- Fallback ORPO/SimPO nếu ref-model vẫn OOM — ghi rõ variant.
- Giữ nguyên test split + common_eval M1.
- Đọc lại LLM Ch4 (preference) ~2–3h.

**Pitfalls to Avoid:**
- **DPO từ RAW base** → generations rác, sai leaderboard. Bắt buộc từ M3 adapter.
- Không precompute_ref_log_probs / load ref đầy đủ → OOM (2 model trong 4GB).
- Beta quá cao (0.5+) trên data nhỏ → collapse; lr SFT 1e-4 áp vào DPO → diverge — dùng ~1e-5.
- Chosen/rejected quá giống (hoặc đều tốt) → loss không hội tụ; filter + assert sau tokenization.
- **Truncation cắt chosen/rejected thành chuỗi giống nhau** → loss~0, margins~0, accuracies~0.5 — giữ max_length phù hợp, filter sau truncation.
- Pairs nhị phân quá dễ (label flip) → win-rate saturate; thêm metric margin trên test prompts, và xem DPO ở đây là “mechanics demo” + confidence calibration, không phải accuracy gain.
- Đánh giá protocol khác M3 → row unfair; label-flip noise làm DPO worse — report cả hai.
- trl API đổi nhanh — ghim version, copy example chạy được trước khi viết nhiều.
- Scaffold `09_optional_dpo.py` dùng lr 5e-5 — **deviate sang 1e-5**, ghi rõ.

**Demo (compelling nhất dự án, trước-sau 1 màn hình):**
1. Plot rewards/margins over steps từ MLflow (TRL đã log).
2. **CÙNG 5 prompt** (chọn prompt mà SFT đã sai) được trả lời bởi SFT-QLoRA vs sau-DPO.
3. Chart DPO loss 300 bước log THẬT đối chiếu synthetic demo chapter12. Ghi `reports/demo_log.md` (timestamp, command, output, run_ids).

---

### Milestone 5: Leaderboard hợp nhất + báo cáo tiếng Việt + reproduction
**Goal:** Hợp nhất 6 strategy thành 1 leaderboard truy vết được, trả lời 5 câu Socratic bằng số tự chạy, kèm reproduction bundle.

**Deliverables:**
- `leaderboard/build.py`: đọc **CHỈ** `mlflow.search_runs()` (0 train lại), filter `tags.status=finished` + required tags (`strategy, dataset, label_budget, seed, data_hash`), aggregate mean±std seeds `{42,43,44}` → `results/leaderboard.csv` + `leaderboard.html` (sort được + bar chart strategy×budget với seed error bars + Pareto quality vs VRAM vs wall-time).
- **Required-tags validator:** row thiếu tag → **fail loudly với danh sách run bị loại** (demo được việc này: 1 run cố tình thiếu tag). Row thiếu `run_id` → reject. Grid sparse: ô chưa chạy = `n/a (not run)`, không phải bắt buộc mọi ô.
- **Budget chung M5:** ít nhất **1 run finished ở 32-shot cho đủ 6 strategy**; ô có ≥3 seeds, ô DPO/SFT-QLoRA ngoài budget chính được ghi “1 seed (budget constraint)”.
- ≥3 chart PNG: macro-F1 vs budget, accuracy vs VRAM, accuracy vs wall-time.
- `REPORT.md` tiếng Việt: giải thích TẠI SAO mỗi khoảng cách (tie ML Ch3 regularization/transfer, LLM Ch4/11/12 paradigms), **5 câu Socratic kèm mean±std tự chạy**:
  1. Head-only yếu vì sao?
  2. SetFit thắng/thua khi nào?
  3. QLoRA đánh đổi gì so với full FT?
  4. DPO cải thiện gì mà SFT không?
  5. Chọn strategy nào cho dữ liệu ~1k mẫu + card 4GB?
  - Scope “trên dataset Rotten Tomatoes, budget Y”, **không claim SOTA**.
- **Reproduction tách 2 lệnh** (bỏ mâu thuẫn ≤2h):
  - `run_all.sh --leaderboard`: đọc mlruns/, 0 train, **<1 phút, offline** (đây là “1 lệnh” demo).
  - `run_all.sh --reproduce-m1`: cold retrain **M1 smoke subset** (2 strategies × 1 seed × budgets {8, full}), **≤2h GPU** (warm cache; cold download loại trừ, ghi rõ).
- `requirements.lock` (pip freeze style, có platform/CUDA variant) + manifest hash dataset **và model revision** + `scripts/warm_cache.sh` (hướng dẫn `pip download` + `hf download` cho air-gapped).
- **Đọc lại** ML Ch10–12, LLM Ch4/11/12 để viết phần “vì sao” (~4–6h).
- Fragment leaderboard render được **NGAY từ đầu M5 với rows M1+M2** (không bao giờ show bảng trống), append M3/M4 sau.
- Export screenshot leaderboard.html làm README hero.

**Success Criteria:**
- `python leaderboard/build.py` rebuild toàn bộ từ mlruns/ + **0 lần train lại**; render offline trong trình duyệt.
- Đủ 6 strategy (head, freeze, full-FT, SetFit, SFT-QLoRA, DPO) ≥1 run finished ở **budget chung 32-shot**, mỗi ô ≥3 seeds hoặc ghi rõ “1 seed (budget constraint)”.
- Mọi row có `run_id` trace về MLflow; validator loại run thiếu tag/status=finished (demo được).
- ≥3 chart PNG + 3 efficiency cột (train time, peak VRAM, trainable params) trên mọi row.
- REPORT.md trả lời 5 câu Socratic với mean±std, mọi claim trace về run_id, không trộn số không tự chạy.
- Cold reproduce: `--leaderboard` <1 phút offline; `--reproduce-m1` ≤2h (warm cache); peak VRAM mọi run ≤3.5GB.

**Time:** 3–4 ngày (12–18 giờ, không cần GPU; gồm 4–6h đọc sách).

**Resources:**
- Chỉ MLflow runs đã có + pandas/matplotlib/mlflow.
- Report tiếng Việt + notebook Socratic; README reproduction bundle.

**Pitfalls to Avoid:**
- Leaderboard script train lại thay vì đọc mlruns/; lẫn run debug/abort → filter `status=finished`.
- Làm tròn mất seed variance — luôn mean±std, không bao giờ 1 con số đơn lẻ.
- Report chỉ tiếng Anh cho learner Việt; claim SOTA.
- Bảng trống khi bắt đầu M5 — render partial (M1+M2) NGAY.
- Row thiếu run_id/tag bị lặng lẽ drop — phải fail loudly.
- Trộn số không tự chạy vào report (nguyên tắc user).
- `mlruns/` bị gitignore mất → reproduction “0 train lại” sinh bảng trống; phải export snapshot `results/runs_snapshot.csv` + commit/note mlruns backup.
- Mâu thuẫn 2 định nghĩa “reproduce” — đã tách 2 lệnh.

**Demo (5 phút):**
Mở `results/leaderboard.html` offline — hover từng row thấy run_id, sort theo peak VRAM, Pareto-filter “best quality under 4GB”. Render bảng NGAY TỪ ĐẦU M5 với rows M1+M2, append M3/M4 sau. Kết thúc bằng walkthrough: chọn 1 row bất ngờ, giải thích qua chương sách, nêu khuyến nghị cho card 4GB; screenshot làm README hero.

---

## Key Success Factors

1. **Gate trước, code sau:** M0 (driver/disk/venv/version spike) → M1 (split + eval + schema chung) → mọi strategy khác. Không pass `smoke_gpu.py` thì không viết strategy.
2. **1 nguồn sự thật cho công bằng:** 1 file split checksummed (`{8,16,32,128,full}` đóng băng từ M1), 1 `common_eval.py`, 1 MLflow tag schema (`strategy, dataset, label_budget, seed, data_hash, status`) + validator fail-loudly.
3. **Chốt quyết định trước, không để “hoặc”:** Rotten Tomatoes + DistilBERT + budget grid `{8,16,32,128,full}` + budget chung cross-track = 32-shot — ghi vào `SPLITS.md`/`DECISIONS.md` trước dòng code đầu tiên.
4. **Determinism có mechanism:** `seeds.py` (torch/np/cuda + cudnn deterministic + warn_only) — tiêu chí delta <1 điểm mới đạt được chứ không phải may mắn.
5. **Eval protocol bất di bất dịch:** selection/early-stop trên val, test đúng 1 lần cuối, few-shot support chỉ từ train — viết vào docstring + unit test.
6. **Demo sớm, có gate mỗi milestone:** M0 1 dòng PASS → M1 1 run MLflow + chart → M2 stopwatch race → M3 100-step VRAM proof → M4 before/after 5 prompt → M5 leaderboard partial từ ngày đầu. Không milestone nào chờ xong mới demo.
7. **Đọc sách là gate cho notebook, không gate cho code:** ML Ch3/10–11 (~6–8h) trước notebook M1; LLM Ch4 (~4–6h) trước M2; LLM Ch4/11/12 (~6–8h) trước M3–M4; tổng đọc ~16–24h, schedule song song, notebook Socratic là checkpoint hiểu bài.
8. **Trung thực số liệu:** mean±std 3 seeds, investigation log khi số đảo/khi lệch sách, gap QLoRA/DPO ghi sign+magnitude+run_ids, không claim SOTA.
9. **Reproduction trung thực:** tách `--leaderboard` (0 train, <1ph) vs `--reproduce-m1` (≤2h GPU warm cache); hash dataset + model revision; snapshot mlruns.

---

## Common Pitfalls

**Môi trường & hạ tầng:**
- ENV-0 sâu hơn “cài torch wheel”: `nvidia-smi` fail ở driver → M0 phải verify driver trước, timebox + nhánh dự phòng (CPU-only encoder track với `vram=NA` tag, hoãn M3/M4 — không âm thầm trượt lịch).
- Disk 98% đầy (12GB free): check ≥15GB, dọn cache trước khi download torch wheel + Qwen.
- Không venv → phá env system; transformers 5.x vs trl/setfit → spike version ở M0, quyết định downgrade 1 lần, ghi vào header lockfile.
- Peak VRAM 3.8GB trên card 4GB quá sát (CUDA context ~0.3–0.5GB) → hạ official ceiling xuống **3.5GB**, đo cả `max_memory_reserved`, `reset_peak_memory_stats()` mỗi run.

**Công bằng & leaderboard:**
- Grid mismatch M1↔M2 (16-shot thiếu) → thêm 16 NGAY từ M1, checksum đóng băng, không regenerate giữa chừng.
- Trộn số offline mechanics (chapter11) vào leaderboard; eval trên support set; eval trên test khi train (scaffold gốc) → đơn vị test cấm.
- Thiếu `data_hash` tag từ M1 → M5 validator loại sạch.
- Cùng seed delta <1 điểm không có deterministic flags → flaky; hạ chuẩn ở 8-shot (≤2–3 điểm) nếu có ghi nondeterminism.
- Runner/debug/abort lẫn vào leaderboard → filter `status=finished` + set status khi crash.

**Kỹ thuật strategy:**
- bf16 trên Turing SM7.5 → fp16 + GradScaler; batch 16/seq 512 trên 4GB → batch 8/seq 128 (encoder) hoặc 1–2 + grad-accum (generative).
- Head lr ~1e-3 vs backbone ~2e-5 → param group riêng; full-FT lr cao ở budget nhỏ → catastrophic forgetting.
- Scaffold hard-code `model.bert` + eval trên test → adapt (attribute discovery, eval_dataset=val).
- QLoRA: quên `pad_token=eos`, quên response-only masking, chỉ LoRA q/v thay vì all-linear, adapter lr sai.
- DPO: từ raw base; ref model 2 bản trong VRAM; lr SFT 1e-4; beta quá cao; truncation làm chosen=rejected → margins 0.
- Parse free-form → metric=0 giống bug training → label-token log-likelihood scorer + adversarial tests.

**Quy trình & con người:**
- Copy code không hiểu → mỗi milestone bắt buộc notebook “vì sao” Socratic trước khi sang milestone sau.
- Claim từ 1 seed / 1 con số → luôn mean±std; trích số không trace về run_id → cấm.
- Time estimate không buffer → +20–30% cho M1/M3/M4; nếu M3 quá 5 ngày → giảm còn 1 seed QLoRA, ghi “1 seed (budget constraint)” (M5 đã cho phép).
- Đọc sách bị coi là “song song không chặn” nhưng lại gating notebook → schedule giờ đọc explicit, notebook viết được cả khi đọc chưa xong (đánh dấu “đọc sau” TODO thay vì block code).