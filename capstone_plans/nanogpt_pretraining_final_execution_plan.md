# nanoGPT Pretraining — Final Execution Plan

## Overview

**Goal:** Tự viết từ zero một GPT char-level (~10.65M params) huấn luyện trên tiny-shakespeare (1.1MB), chạy hoàn toàn offline trên laptop Quadro T1200 4GB, với kỷ luật "giải thích tại sao + tự kiểm chứng mọi số liệu" — mọi claim đều trỏ về artifact PNG/CSV/log đã lưu.

**Hardware truth:** Quadro T1200 (Turing sm_75) — KHÔNG có bf16, bắt buộc fp16+GradScaler hoặc fp32. Effective batch 64 qua grad accumulation (32×2). Wall-clock full 5000 iter ≈ 1–2.5 giờ (không phải 3 phút như A100).

**Tổng thời gian thực tế:** ~35–45 giờ (coding + GPU + đọc sách song song), trải đều trong 7–10 ngày part-time. Con số này là tổng trung thực của các milestone bên dưới — không phải 15–25 giờ.

**Triết lý xuyên suốt:**
- Baseline trước, phức tạp sau (Bigram → Attention thủ công → GPT)
- Viết tay TRƯỚC, đối chiếu nanoGPT SAU
- Gate cứng trước mỗi run dài (GPU verify → overfit-1-batch → 1000-iter smoke)
- Mọi claim trỏ về artifact đã lưu

---

## Milestones

### Milestone 0: Pre-flight — Môi trường + Đóng băng offline

**Goal:** Xác nhận CUDA chạy được, đóng băng môi trường, tải asset một lần rồi offline vĩnh viễn. Nếu M0 fail → không viết dòng code nào tiếp.

**Deliverables:**
- `requirements.txt` ghim chính xác: `torch==2.x.x+cu124` (index URL), `numpy<3`, `matplotlib`, `pytest`
- `env_report.txt`: output của `nvidia-smi`, `python -V`, `torch.version.cuda`, `torch.cuda.get_device_capability()` (phải ra `(7, 5)` = Turing)
- `verify.py`: in `cuda.is_available()`, tên GPU (substring "T1200"), VRAM free, benchmark matmul 2000×2000
- Download 1 lần: `input.txt` (tiny-shakespeare ~1.1MB, lưu sha256), torch cu124 wheel (~2.5GB), và (tùy chọn) corpus tiếng Việt `truyen_kieu.txt` (~1–2MB) vào `data/vietnamese/`
- Git init + `.gitignore` (che `out/`, `*.bin`, `*.pt`, `__pycache__`, venv)
- Smoke test offline: rút mạng, chạy `python verify.py` + `python -c "import torch; assert torch.cuda.is_available()"`

**Success Criteria:**
- `torch.cuda.is_available() == True`
- GPU name chứa "T1200"; device capability = `(7, 5)` → xác nhận KHÔNG có bf16
- VRAM free ≥ 3.0GB (sau khi đóng browser/app chiếm GPU)
- Matmul 2000×2000 trên CUDA < 1.0s (ngưỡng rộng, chỉ để xác nhận CUDA hoạt động)
- Disk free ≥ 8GB (cho wheel + checkpoints + venv)
- Offline smoke test PASS sau khi rút mạng

**Time:** 30–60 phút

**Resources:**
- NVIDIA driver ≥ 525, `nvidia-smi`
- PyTorch wheel cu124: `pip install torch --index-url https://download.pytorch.org/whl/cu124`
- tiny-shakespeare: `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
- Mirror dự phòng: lưu local copy sau lần tải đầu; nếu GitHub raw chậm, dùng `wget` với retry

**Pitfalls to Avoid:**
- Cài nhầm torch CPU-only từ PyPI mặc định → bắt buộc dùng `--index-url`
- Driver < 525 không tương thích cu124 → kiểm tra `nvidia-smi` trước
- Browser/IDE chiếm VRAM → đóng trước khi đo VRAM free
- Wheel ~2.5GB, venv ~1GB, checkpoints ~3GB → cần ≥8GB disk free
- Quên `.gitignore` → commit nhầm `*.bin`, `ckpt.pt` làm repo phình to

**Demo:** Terminal shot `verify.py` in "GPU OK: Quadro T1200 | torch 2.x+cu124 | sm_75 | VRAM 3.8GB free | matmul 0.4s" — đây là GATE, không qua thì dừng.

---

### Milestone 1: Data pipeline — Char tokenizer + get_batch

**Goal:** Xây `prepare.py` build vocab char-level (65 ký tự), chia train/val 90/10 contiguous (KHÔNG shuffle để tránh leakage), xuất `train.bin`/`val.bin` (uint16) + `meta.pkl`, và `get_batch()` trả `(x, y)` với `y[t] == x[t+1]`. Đọc song song LLM Ch2 (tokenization).

**Deliverables:**
- `data/shakespeare_char/prepare.py`: stoi/itos 65 ký tự, encode/decode, split 90/10 contiguous
- `train.bin` (~2.0MB uint16) + `val.bin` (~0.22MB) + `meta.pkl`
- `get_batch(split, batch_size, block_size)` trả `x, y` LongTensor shape `(B, T)` với `y = x[:, 1:]` shift đúng
- `tests/test_data.py`: roundtrip `encode(decode(ids)) == ids`; train/val không overlap; boundary test (slice cuối data không off-by-one)
- Script demo: decode 3 cửa sổ 256 ký tự ngẫu nhiên + histogram tần suất ký tự (matplotlib)
- Commit git tag `m1-data-ok`

**Success Criteria:**
- `vocab_size == 65` chính xác
- `train.bin` ≈ 2.0MB, `val.bin` ≈ 0.22MB (uint16 = 2 bytes/token × 90%/10% của 1,115,394 tokens) — sai số ±3%
- Batch `(x, y)` đúng shape `(B, T)`; `assert (y == x[:, 1:]).all()` trên 100% token của 1 batch
- Roundtrip encode/decode PASS trên 1000 ids ngẫu nhiên
- Train/val split contiguous, không token nào overlap
- `pytest tests/test_data.py` PASS
- Chạy được hoàn toàn với network đã ngắt

**Time:** 3–5 giờ (0.5–1 ngày)

**Resources:**
- Python 3.10–3.12 + venv đã cài từ M0
- `numpy`, `matplotlib`, `pytest`
- tiny-shakespeare `input.txt` đã tải ở M0
- Đối chiếu: `github.com/karpathy/nanoGPT/data/shakespeare_char/prepare.py` — chỉ đọc SAU khi tự viết xong
- Sách: LLM Ch2 (tokenization) — đọc song song, 1–2 giờ

**Pitfalls to Avoid:**
- Shuffle train/val theo token → leakage; phải chia contiguous theo vị trí
- Quên shift label: `y` phải là `x[:, 1:]`, nếu `y == x` model học "giữ nguyên ký tự"
- Encode bằng bytes thay vì char → vocab 256, sai mục tiêu char-level
- Dùng uint8 nhưng ghi kích thước uint16 (hoặc ngược lại) → gate file size fail sai; chốt uint16 cho khớp nanoGPT
- Re-download `input.txt` mỗi lần → cache local, `prepare.py` chỉ fetch khi file thiếu
- Không set seed khi random batch → khó reproduce
- Slice off-by-one ở ranh giới `block_size` khi `data` còn ít hơn `block_size` token cuối file

**Demo:**
- **Kỹ thuật:** In 3 cửa sổ 256 ký tự decode từ `train.bin` + bảng thống kê (vocab 65, train/val bytes, roundtrip PASS) + histogram matplotlib
- **Không kỹ thuật:** "Đây là 100 ký tự đầu dữ liệu Shakespeare thật" — cho thấy pipeline sinh dữ liệu hoạt động

---

### Milestone 2: Transformer model từ zero (Bigram → Attention → GPT)

**Goal:** Milestone khó nhất. Theo triết lý "baseline trước, phức tạp sau": (a) Bigram baseline làm mốc số liệu; (b) CausalSelfAttention thủ công + heatmap; (c) MultiHead + MLP + pre-LN Block; (d) GPT đầy đủ ~10.65M params. Đọc LLM Ch3 TRƯỚC khi viết attention (dành 2–3 giờ đọc hiểu).

**Deliverables:**
- `BigramLanguageModel` baseline + đo val loss trên cùng `eval_iters=200`
- **Sub-gate 2a:** `CausalSelfAttention` thủ công (nn.Linear + softmax + tril mask) + heatmap layer 0 head 0 + causal perturbation test
- `model.py`: `GPTConfig` dataclass, `MultiHeadAttention`, `MLP` (4x, GELU), `Block` pre-LN, `GPT` với forward trả `(logits, loss)`
- `generate(idx, max_new_tokens, temperature, top_k)` — argmax khi temp=0, crop context theo `block_size`
- Heatmap attention: `imshow` row 0 layer 0 head 0 — zero tuyệt đối phía trên đường chéo (đường chéo = 1, tự-attend)
- `tests/test_model.py`: shape `(B,T,V)`; causal perturbation (đổi token tương lai → logits quá khứ KHÔNG đổi); param count ≈ 10.65M ±5%; 100 fwd/bwd không NaN với batch=4, T=64
- Overfit 1 batch (dropout=0): loss < 0.5 trong ≤200 step
- Commit tag `m2-model-ok`

**Success Criteria:**
- **Bigram val loss ≈ 2.5–2.6** (entropy thực nghiệm của phân phối ký tự Shakespeare — KHÔNG phải ln(65); ln(65) ≈ 4.17 là uniform baseline)
- **Init loss ≈ ln(65) ≈ 4.17 ± 0.1** (test: `assert abs(init_loss - math.log(65)) < 0.1`)
- GPT forward trả logits `(B, T, 65)`; tổng tham số ≈ 10.65M ± 5% (tính cả tied embedding)
- Causal perturbation test PASS; attention heatmap có zero tuyệt đối phía trên đường chéo; mỗi row softmax sum = 1
- Overfit 1 batch (dropout=0): train loss < 0.5 sau ≤200 step — chứng minh gradient chạy đúng
- 100 forward/backward steps không NaN, gradient norm hữu hạn (< 1e4)
- `generate()` với temp=0 + seed cố định → deterministic; 50 token đầu không crash, tất cả ids ∈ [0, 65)
- `pytest tests/test_model.py` PASS

**Time:** 10–14 giờ (2–3 ngày) — gồm 2–3 giờ đọc LLM Ch3 trước khi viết attention

**Resources:**
- PyTorch + matplotlib (đã có từ M1)
- Đối chiếu: nanoGPT `model.py` — đọc SAU KHI tự viết xong từng phần
- Sách: **LLM Ch3 (attention/transformer) — đọc 2–3 giờ TRƯỚC khi viết `CausalSelfAttention`**; ML Ch11 (init/pre-LN) đọc song song
- Không dataset mới — dùng bin đã có ở M1

**Pitfalls to Avoid:**
- Quên causal mask → model "cheat" nhìn tương lai; luôn visualize heatmap để tự kiểm chứng
- Heatmap "strictly lower-triangular" là SAI — đường chéo phải = 1 (self-attend); chỉ phía trên đường chéo mới = 0
- Quên scale `1/sqrt(d_k)` → softmax bão hòa
- Không dùng pre-LN → training unstable với `n_layer >= 6`
- Positional embedding quên chiều T hoặc crop khi generate vượt `block_size`
- Overfit test chạy với dropout=0.2 → gate fail oan; phải override `dropout=0` cho sanity test
- Copy nanoGPT rồi "hiểu" giả — viết tay trước, đối chiếu sau
- Nếu kẹt >2 giờ ở causal mask: cho phép dùng `F.scaled_dot_product_attention(is_causal=True)` sớm, giữ bản thủ công làm artifact

**Demo:**
- **3 panel chứng minh toán học:** (1) bảng tham số từng module ≈ 10.65M; (2) "init loss 4.17 ≈ ln(65)" + causal test PASS; (3) heatmap attention — zero phía trên đường chéo
- **Wow đầu tiên:** side-by-side sample bigram (val 2.56, "rác có cấu trúc") vs sample GPT chưa train
- **Artifact:** 1 PNG heatmap + 1 bảng log params

---

### Milestone 3: Training loop + 1000-iter smoke + Resume test

**Goal:** Viết `train.py` hoàn chỉnh, chứng minh loop đúng qua overfit-1-batch nghiêm ngặt, chạy 1000-iter smoke, test checkpoint resume. KHÔNG launch full 5000-iter ở đây (đó là việc của M4).

**Deliverables:**
- `train.py`: `get_lr` (warmup 100 + cosine decay về `min_lr=1e-4`, `lr_decay_iters = max_iters`), `configure_optimizers` (decay only 2D params), `get_batch` từ memmap, loop chính với `zero_grad(set_to_none=True)`
- `estimate_loss()`: `model.eval()` + `torch.no_grad()`, trung bình `eval_iters=200` batch
- Checkpoint save/load: `{model, optimizer, iter, best_val_loss, config, rng_state}` mỗi `eval_interval=250`
- **Save ckpt tại iter 0** (untrained model, cùng seed/prompt) — để M4 có "before" artifact
- `config/train_shakespeare_char.py`: batch 32 + grad_accum 2 (effective 64), block 256, 6L/6H/384d, max_iters 5000
- CSV log (iter, train_loss, val_loss, lr, ms/iter, peak VRAM) + script vẽ loss curve
- **Resume test:** train 200 iter → save → kill → resume → assert iter/lr/best_val_loss tiếp tục đúng quỹ đạo, eval loss khớp pre-save trong sai số < 1e-4
- `tests/test_train.py`: overfit 1 batch loss < 0.1 trong ≤300 step (dropout=0)
- Commit tag `m3-loop-ok`

**Success Criteria:**
- Loss giảm từ ~4.17 xuống < 2.6 trong 1000 iter đầu; vượt mốc bigram 2.56 trong vài trăm iter đầu
- Overfit 1 batch (dropout=0): train loss < 0.1 trong ≤300 step — GATE quan trọng nhất trước run dài
- Không NaN/loss spike trong 1000-iter smoke; peak VRAM < 3.8GB (log `torch.cuda.max_memory_allocated`)
- Resume test PASS: save → load → eval loss khớp trong < 1e-4; iter/lr tiếp tục đúng
- Train/val gap ≈ 0.05–0.15 (bình thường với 1MB data); eval luôn chạy ở `model.eval()` (dropout tắt)
- `loss.csv` + PNG curve tồn tại; tokens/sec ổn định ±10% sau step 100
- **Đo tokens/sec thực tế ở step 1000** → dùng để extrapolate wall-clock 5000 iter cho M4
- `pytest tests/test_train.py` PASS

**Time:** 5–8 giờ coding + 15–30 phút GPU cho 1000-iter smoke

**Resources:**
- PyTorch + numpy + matplotlib (đã có)
- Checkpoint output vào `out-shakespeare-char/`
- KHÔNG dùng wandb (dùng CSV/stdout, tránh login wall)
- Tham chiếu: nanoGPT `config/train_shakespeare_char.py` để đối chiếu hyperparameter
- Sách: ML Ch4 (Adam/gradient descent) đọc song song

**Pitfalls to Avoid:**
- Quên `optimizer.zero_grad()` hoặc `set_to_none=True` → grad tích lũy, loss không giảm (bug #1 người viết loop lần đầu)
- Quên `model.eval()` + `no_grad` khi `estimate_loss` → dropout bật, val sai lệch
- LR quá cao (1e-2) gây spike; warmup quá ngắn → NaN đầu training
- Weight decay áp cho bias/LayerNorm → sai nanoGPT `configure_optimizers`
- `scaler.unscale_(optimizer)` PHẢI chạy TRƯỚC `clip_grad_norm_` (dành cho M4 khi dùng AMP)
- Loss không chia cho accumulation steps → gradient quá lớn
- Không checkpoint định kỳ → laptop sleep mất run 2 giờ
- `lr_decay_iters` quên set = `max_iters` → cosine không decay đúng
- Chỉ nhìn train loss — kết luận phải dựa trên val loss + `eval_iters >= 100`

**Demo:**
- **60 giây overfit-1-batch live:** loss sụp từ 4.2 xuống < 0.1 trên terminal — chứng minh loop + gradient hoạt động
- **Stream log thật:** "iter 500: train 2.31, val 2.35, lr 9.8e-4" + loss curve live
- **Khoảnh khắc tâm lý:** video 30 giây lúc loss vượt mốc bigram 2.56
- **Resume drill live:** save tại iter 600 → kill → resume → curve tiếp tục mượt (chống laptop sleep)
- **Fallback:** nếu full run chưa kịp, curve 1000 iter là demo đủ

---

### Milestone 4: Full 5000-iter run + Sampling + AMP benchmark

**Goal:** Launch full run duy nhất, xây `sample.py`, benchmark AMP vs fp32, tạo "money shot" before/after.

**Deliverables:**
- `sample.py`: `--out_dir`, `--prompt`, `--temperature`, `--top_k`, `--max_new_tokens`; `model.eval()` + `torch.inference_mode()`; crop context theo `block_size`; seed cố định để reproducible
- 3 sample temperature 0.3/0.8/1.2 đặt cạnh nhau trong `samples.md`
- Lớp AMP: `torch.amp.autocast('cuda', float16)` + `torch.amp.GradScaler('cuda')` (API MỚI PyTorch 2.x, KHÔNG dùng `torch.cuda.amp.*` deprecated)
- Benchmark protocol: cùng checkpoint, cùng seed, cùng `eval_iters=200`, đo 50 iter sau 10 warmup; ghi `tokens/sec` mean±std + `torch.cuda.max_memory_allocated()`
- `benchmark.md`: batch sweep 16/32/64, fp32 vs AMP, VRAM trước/sau
- **Full run 5000 iter hoàn tất:** ckpt best-val + loss curve PNG (annotate warmup/decay) + log tokens/sec
- Checkpoint round-trip test: save tại iter N, reload, eval loss khớp pre-save trong < 1e-4
- Commit tag `m4-run-ok`

**Success Criteria:**
- `sample.py` chạy không crash ở temperature 0.8/1.0; temperature 0 (argmax) deterministic với seed cố định
- **Sample quality (đo được):** ≥95% token sinh ra thuộc vocab; distinct-2 ratio ≥ 0.6 trên 500 token; không có 20+ ký tự lặp lại liên tục; ≥3 phrase Shakespeare điển hình ("the ", "king ", "\n") trong 500 token
- AMP val loss khớp fp32 ± 0.05 (eval cùng checkpoint, cùng seed, cùng `eval_iters=200`); peak VRAM < 3.8GB ở batch 32 + accum 2
- **Full 5000 iter ≤ 2.5 giờ wall-clock trên T1200** (không OOM, không NaN); tham chiếu A100 ~3 phút chỉ để so sánh tốc độ, KHÔNG phải target
- **Val loss ≤ 1.7** (hard gate); stretch ≤ 1.55 (tiến gần 1.47 của A100 — cùng config + cùng iter thì val gần như hardware-independent, chênh lệch chủ yếu do AMP numerics/seed)
- Train loss < 1.6, val loss < 1.7; curve không spike > 0.3 giữa 2 eval liên tiếp; train-val gap < 0.2
- **Money shot:** sample iter-0 (từ ckpt M3 lưu) vs best ckpt cùng seed/prompt "ROMEO:" khác biệt rõ rệt
- Tokens/sec AMP ghi nhận được (target stretch ≥ 1.3x; nếu < 1.3x thì ghi nhận + giải thích do small-batch memory-bound trên Turing)

**Time:** 5–8 giờ coding + 1.5–2.5 giờ GPU busy cho full run + benchmark

**Resources:**
- Checkpoint M3 + `meta.pkl` + ckpt iter-0 đã lưu
- PyTorch 2.x (`torch.amp` API), `nvidia-smi`
- matplotlib cho loss curve; `samples.md` để paste demo
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` nếu cần
- Pre-run checklist: cắm nguồn, đóng browser/app GPU, disk ≥5GB free, test resume 1 lần

**Pitfalls to Avoid:**
- Sampling khi model còn `train()` mode → dropout nhiễu; quên `torch.inference_mode()` → autograd chiếm VRAM
- Temperature chia 0; áp temperature SAU softmax → SAI (phải chia raw logits TRƯỚC softmax)
- Sai AMP API cũ (`torch.cuda.amp.*` deprecated) → dùng `torch.amp.autocast('cuda')`/`GradScaler('cuda')`
- `backward` NGOÀI `autocast`; `scaler.step`/`update` đúng chuỗi
- Chọn ckpt "latest" thay vì best-val khi sample
- `torch.compile` lần đầu có thể fail trên Turing/driver cũ → `--compile=False` trước, bật sau; prefix `_orig_mod.` khi load ckpt
- Laptop hết pin/nóng throttle → cắm nguồn, theo dõi `nvidia-smi`, cap iter nếu cần
- Quên save ckpt iter-0 → mất "before" artifact cho money shot
- Kỳ vọng val 1.47 chính xác trên T1200 — mục tiêu ≤1.7 là đủ; 1.47 là A100 reference

**Demo:**
- **Money shot:** terminal side-by-side sample iter-0 (rác) vs best ckpt cùng seed/prompt "ROMEO:"
- **Temperature trio:** 3 phiên bản 0.3/0.8/1.2 đặt cạnh nhau giải thích bias-variance
- **Benchmark table:** "fp32: Xk tok/s, AMP: Yk tok/s, VRAM 2.1GB→1.4GB" + clip `nvidia-smi`
- **Full loss curve PNG** annotate mốc warmup/decay và dòng "A100: 3 min / 1.47 — T1200: ~2h / ≤1.7"
- **Artifact:** 1 PNG curve + 1 `samples.md` + 1 `benchmark.md`

---

### Milestone 5: Experimentation, ablation & báo cáo tổng kết

**Goal:** Biến project thành kết quả đo lường được. Sweep nhỏ, ablation có chủ đích, báo cáo 1 trang với mọi claim trỏ về artifact.

**Deliverables:**
- `sweep_hyperparams.py`: nhận CLI args (`--learning-rate`, `--dropout`, `--n-layer`, `--block-size`, `--seed`) override config; chạy N config × 1000 iter, ghi CSV `{config, seed, best_val_loss, wall_time, tok_s}`
- **Sweep matrix:** 4 run × 1 seed (screening): dropout {0, 0.2}, lr {3e-4, 1e-3}, n_layer {4, 6}, block {128, 256} — mỗi run chỉ đổi 1 hyperparameter
- **Confirmation runs:** top-2 config × 2 seeds (tổng 4 run nữa) cho claim quan trọng
- **Ablation ≥3 dòng:** baseline vs no-warmup vs lr=3x — mỗi dòng val loss + 3 dòng sample + dự đoán trước (no-warmup → spike/NaN; lr cao → divergence)
- Overlay loss curve nhiều run (1 PNG)
- README tiếng Việt: sơ đồ kiến trúc, giải thích từng quyết định, map chương sách (LLM Ch2/3, ML Ch4/11/15), so sánh với nanoGPT 1.47
- `verify_report.py`: quét mọi đường dẫn artifact trích trong README, assert file tồn tại
- **(Tùy chọn, timebox 2 giờ):** `prepare_vi.py` + 1 sample tiếng Việt (vocab đo thực tế 150–250 với NFC, roundtrip test, không mojibake) — chỉ làm SAU khi core report xong
- Commit tag `m5-done`

**Success Criteria:**
- Bảng sweep ≥4 run screening + 4 run confirmation, mỗi run seed ghi rõ trong CSV; chỉ đổi 1 hyperparameter/run screening
- **Best val ≤ 1.55–1.6 tính trên full 5000-iter run của config thắng** (KHÔNG phải sweep 1000-iter — sweep chỉ để ranking, kỳ vọng val ~1.7–1.9 ở 1000 iter)
- ≥2 insight thực được nêu, mỗi insight kèm ≥2 con số trỏ về CSV/PNG đã lưu (ví dụ: "dropout 0.2 tốt hơn 0 vì val lệch 0.08, sample đa dạng hơn")
- Ablation chứng minh được "tại sao": no-warmup spike/NaN, lr cao divergence, bigram floor ≈ 2.5 — có số liệu + sample
- Kết luận quan trọng có ≥2 seed (val loss lệch < 0.05)
- Mọi claim trong README trỏ về artifact PNG/CSV/log đã lưu (verify_report.py PASS)
- Tổng thời gian dự án: 35–45 giờ (coding + GPU + đọc sách)
- **(Tùy chọn)** Pipeline tiếng Việt chạy được, sample không mojibake, vocab đo được ghi vào README

**Time:** 8–12 giờ (2–3 ngày)

**Resources:**
- Checkpoint + config đã có; GPU T1200 (mỗi run 1000 iter ≈ 12–30 phút trên T1200, suy từ tokens/sec M3)
- matplotlib cho overlay curve
- Corpus tiếng Việt `data/vietnamese/truyen_kieu.txt` đã tải ở M0
- Đối chiếu cuối: README nanoGPT (val ~1.47 A100) làm bằng chứng đạt chuẩn
- Sách: ML Ch4 (Adam), Ch11 (LR schedule/dropout/init), LLM Ch2/3 (tokenization/attention) — đọc để viết phần "tại sao"

**Pitfalls to Avoid:**
- Sweep quá lớn trên GPU yếu → chia nhỏ 1000 iter/run; đổi 2 hyperparameter 1 lúc → confound
- Chỉ nhìn train loss (phải so val); `eval_iters` quá nhỏ → noise
- Kết luận từ 1 run — cần tối thiểu 2 seed cho claim quan trọng
- Nhầm "loss thấp = model tốt" — phải kèm sample chất lượng; overfit trên 1MB data là BÌNH THƯỜNG
- Scope creep: OpenWebText/GPT-2 124M pretraining — out of scope tuyệt đối trên 4GB
- Tiếng Việt: không normalize NFC/UTF-8 → vocab sai hoàn toàn; dedupe và clean whitespace trước; vocab ~150–250 (không phải 100–150)
- Copy nanoGPT thay vì tự viết rồi giải thích — đối chiếu chỉ là bước cuối
- Sweep 1000 iter dùng cosine schedule co lại theo 1000 → confound với config chính decay 5000; ghi rõ đây là screening, claim publish cần confirmation run dài hơn
- Phần tiếng Việt tùy chọn thành scope creep → timebox 2 giờ, chỉ làm SAU khi core report xong

**Demo:**
- **Artifact 1 trang:** bảng hyperparameter sweep + overlay loss curve + 2 đoạn sample khác config + bảng ablation 3 dòng
- **Conclusion 1 đoạn:** "tại sao config tốt nhất thắng" trỏ vào số liệu
- **(Tùy chọn)** Sample tiếng Việt: câu Truyện Kiều — demo mạnh nhất cho learner Việt
- **Slide đóng:** bảng baseline-vs-model {bigram ≈ 2.5, ablation, full model 1.5–1.7, params, wall time} + câu "attention + depth mua được ~1 nat so với bigram"
- Mọi claim trên slide trỏ về PNG/CSV/log đã lưu

---

## Key Success Factors

1. **Gate-first discipline:** M0 GPU verify → M2 overfit-1-batch → M3 1000-iter smoke → M4 full run. Không run dài nào bắt đầu khi gate trước chưa PASS.

2. **Self-verification anchors đúng:**
   - Uniform/untrained baseline: `ln(65) ≈ 4.17` (KHÔNG phải 2.56)
   - Bigram empirical floor: `≈ 2.5–2.6` (entropy phân phối ký tự Shakespeare)
   - Param count: `≈ 10.65M ± 5%` (tính cả tied embedding)
   - File sizes uint16: `train ≈ 2.0MB`, `val ≈ 0.22MB`

3. **Hardware honesty:** T1200 4GB → fp16+GradScaler (không bf16), effective batch 64 qua accumulation, wall-clock 1–2.5h cho 5000 iter, val target ≤1.7 (stretch 1.55).

4. **Artifact-per-claim:** Mọi con số trong README M5 phải trỏ về file PNG/CSV/log đã lưu. `verify_report.py` tự động kiểm tra.

5. **Write-first, reference-later:** Tự viết tay từng module RỒI mới đối chiếu nanoGPT. Book reading (LLM Ch2/3, ML Ch4/11) song song nhưng có budget giờ rõ (2–3h cho Ch3 trước M2 attention).

6. **Offline-first thật sự:** M0 tải tất cả asset 1 lần (torch wheel, input.txt, optional Vietnamese corpus), M1–M5 chạy hoàn toàn offline.

7. **Reproducibility hygiene:** `requirements.txt` ghim version, git tag mỗi milestone, seed cố định ghi vào CSV, checkpoint lưu config+rng_state.

---

## Common Pitfalls (Cross-Milestone)

**Environment:**
- Torch CPU-only nhầm → M0 verify.py chặn
- Driver < 525 không tương thích cu124 → M0 `nvidia-smi` check
- Browser/app chiếm VRAM → đóng trước mọi benchmark

**Data:**
- Shuffle train/val → leakage; phải contiguous
- `y != x[:, 1:]` → model học identity, loss không giảm
- uint8 vs uint16 nhầm → file size gate fail sai

**Model:**
- Quên causal mask → val đẹp giả, generation lộ
- Quên `1/sqrt(d_k)` scale → softmax bão hòa
- Không pre-LN với `n_layer >= 6` → unstable
- Heatmap "strictly lower-triangular" là SAI — đường chéo phải = 1

**Training loop:**
- Quên `zero_grad(set_to_none=True)` → grad tích lũy
- Quên `model.eval()` + `no_grad` khi eval → dropout bật
- `scaler.unscale_` SAU `clip_grad_norm_` → SAI (phải TRƯỚC)
- `backward` trong `autocast` → SAI (phải NGOÀI)
- Weight decay áp cho bias/LayerNorm → sai
- Loss không chia cho accumulation steps
- `lr_decay_iters != max_iters` → cosine không decay đúng

**Sampling:**
- `model.train()` khi sample → dropout nhiễu
- Temperature chia sau softmax → SAI (phải chia raw logits)
- Quên crop context theo `block_size` → position index out of range
- Quên `torch.inference_mode()` → autograd chiếm VRAM

**Operations:**
- Laptop sleep mất run 2 giờ → checkpoint mỗi 250 iter + resume test
- Disk đầy (~3GB checkpoints) → giữ best-val + latest 3, xóa intermediate
- Thermal throttle → cắm nguồn, theo dõi `nvidia-smi`
- Full run > 3 giờ → fallback `max_iters=3000`, target val ≤1.8

**Scope creep:**
- OpenWebText/GPT-2 124M → out of scope tuyệt đối
- Tiếng Việt tùy chọn → timebox 2 giờ, chỉ làm SAU core report
- wandb login wall → dùng CSV/stdout

**Debugging playbook khi gate fail:**
- Overfit không giảm → kiểm tra `y == x[:, 1:]`, `zero_grad`, LR, loss/accum
- NaN ở iter N → giảm LR, kiểm tra grad norm, warmup đủ chưa, AMP scaler stuck
- Causal test FAIL → in mask matrix trước/sau softmax, xác nhận zero phía trên đường chéo
- OOM → batch 16 + accum 4, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, đóng app GPU
- Val không giảm sau 1000 iter → kiểm tra LR schedule, dropout, `eval_iters` noise, data shift