# nanoGPT Pretraining

## Overview

Xây dựng và huấn luyện một GPT thu nhỏ (≈10.65M tham số, 6 lớp/6 head/384 chiều, block 256) trên dữ liệu tiny-shakespeare (char-level, vocab=65) bằng pipeline viết tay từ zero — bigram → attention thủ công → GPT đầy đủ → training loop → sampling/AMP → ablation/báo cáo. Phần cứng: **Quadro T1200 4GB (Turing sm_75, không có bf16 → bắt buộc fp16+GradScaler hoặc fp32)**. Thiết kế **offline-first**: tải PyTorch cu124 wheel + tiny-shakespeare một lần khi còn mạng, sau đó chạy hoàn toàn offline.

**Mục tiêu:** val loss ≈ 1.5–1.7 (tham chiếu nanoGPT trên A100: 1.47 — khác biệt chủ yếu là wall-clock, không phải hội tụ; cùng config + 5000 iter thì val kỳ vọng ≈ 1.47 ± nhỏ trên bất kỳ GPU nào), và mỗi claim đều trỏ về artifact PNG/CSV/log đã lưu (kỷ luật: giải thích tại sao + tự chạy xác minh).

**Ngân sách thời gian trung thực: ~35–45 giờ** (coding + GPU wait, chưa gồm ~4–6 giờ đọc sách song song):

| Milestone | Coding | GPU busy |
|---|---|---|
| M1 | 4–6h | ~10 phút |
| M2 | 10–14h (có buffer đọc LLM Ch3) | ~15 phút |
| M3 | 5–8h | ~30–60 phút (1000-iter smoke) |
| M4 | 5–8h | **1–2.5 giờ** (full 5000-iter) |
| M5 | 8–12h | ~1.5–3 giờ (sweep + ablation) |
| **Tổng** | **32–48h** | **~3–6h** |

**Đọc sách song song (không chặn code, nhưng nên trước phần tương ứng):** LLM Ch2 (tokenization) song song M1; LLM Ch3 (attention) đọc ~2–3h trước khi viết attention ở M2; ML Ch4/11/15 cho phần "tại sao" ở M3/M5.

---

## Milestones

### Milestone 1: Môi trường GPU + Data pipeline (char tokenizer)

**Goal:** GATE môi trường phải PASS ngay phút đầu (CUDA OK trên Quadro T1200), rồi dựng data pipeline char-level hoàn chỉnh chạy được offline.

**Deliverables:**
- `verify.py`: in `torch.cuda.is_available()`, tên GPU (match substring `T1200` — driver có thể report `T1200 Laptop GPU`), VRAM free, benchmark matmul 2000×2000 trên CUDA; in thêm `torch.__version__`, `torch.version.cuda`, device capability (sm_75)
- Repo git: `data/shakespeare_char/`, `config/`, `out-shakespeare-char/`, `tests/`, `.gitignore` (input.txt, *.bin, ckpt, out/)
- `requirements.txt` pin: torch cu124 (index-url wheel), numpy<3, matplotlib, pytest — cài MỘT LẦN khi còn mạng (~2.5GB)
- `input.txt` (tiny-shakespeare 1,115,394 bytes) tải 1 lần → offline vĩnh viễn; có sha256 để verify; (tuỳ chọn) tải sẵn corpus tiếng Việt 1–2MB vào `data/vietnamese/` trong cửa sổ online này
- `data/shakespeare_char/prepare.py`: stoi/itos vocab=65, encode/decode, split **contiguous 90/10 theo vị trí** (không shuffle), ghi `train.bin` + `val.bin` (**uint16**, khớp nanoGPT) + `meta.pkl`; assert `file_size == n_tokens * dtype.itemsize`; chỉ fetch khi file thiếu
- `get_batch(split, batch_size, block_size)` → (x, y) LongTensor (B, T), y = x shift 1; seed cố định cho random index
- Demo decode 3 cửa sổ 256 ký tự ngẫu nhiên từ train.bin + histogram tần suất ký tự (matplotlib)
- Unit test (pytest): encode(decode(ids))==ids roundtrip; train/val không overlap; y[t]==x[t+1] trên 100% token của 1 batch; kích thước file khớp `n_tokens * 2`

**Success Criteria:**
- `python -m pytest tests/ -q` → PASS
- `torch.cuda.is_available()==True`; GPU name chứa `T1200`; matmul 2000×2000 CUDA < 1.0s (mục tiêu < 0.5s, nhận pass với <1.0s nếu driver/thermal — ghi log nếu lệch)
- VRAM: dùng **`torch.cuda.max_memory_allocated()` khi train step 1 batch < 3.8GB** làm gate cứng; "free ≥ 3.0GB" chỉ là pre-check với ghi chú đóng browser/app chiếm GPU (không dùng free ≥3.5GB làm gate cứng — flaky)
- `vocab_size == 65`; `train.bin ≈ 2.0MB`, `val.bin ≈ 0.22MB` (**uint16 = 2 byte/token**; nếu dùng uint8 thì ~1.00MB/~0.11MB — chốt uint16 cho khớp nanoGPT); check bằng `n_bytes == n_tokens × 2`, không check số tròn sai
- Batch (x, y) đúng shape (B, T); assert y[t]==x[t+1] trên 100% token 1 batch
- Roundtrip decode 100% token PASS; train/val contiguous, không lệch
- Offline check: ngắt network → prepare.py (skip khi file có) + pytest vẫn PASS
- Environment freeze: requirements.txt commit + `env_report.txt` (torch/cuda/driver versions)

**Time:** 0.5–1 ngày (~4–6 giờ)

**Resources:**
- Python 3.10–3.12 + venv; PyTorch cu124 wheel (cài 1 lần khi online); numpy<3, matplotlib, pytest
- tiny-shakespeare: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt (tải 1 lần, có mirror local dự phòng)
- NVIDIA driver ≥ 525, nvidia-smi
- Đối chiếu nanoGPT `data/shakespeare_char/prepare.py` — chỉ đọc SAU khi tự viết xong
- Sách: LLM Ch2 song song (không chặn)

**Pitfalls to Avoid:**
- Cài nhầm torch CPU-only từ PyPI mặc định → phải dùng `--index-url .../whl/cu124` và verify CUDA ngay phút đầu
- Trộn train/val theo từng token (leakage) → chia contiguous theo vị trí 90/10
- Quên shift label: y phải là x[1:] — nếu y==x model học "giữ nguyên ký tự", loss không xuống
- Encode bằng bytes thay vì char → vocab 256, sai mục tiêu char-level
- Re-download mỗi lần → cache local + sha256, prepare.py chỉ fetch khi thiếu
- Kích thước file uint16 là ~2.0MB/0.22MB (KHÔNG phải 1.05/0.11 — số đó là uint8)
- Slice index off-by-one ở ranh giới block_size; không set seed khi random batch
- Gate VRAM free flaky → đo peak allocated lúc train thay thế

**Gate-failure playbook (M1):** `cuda.is_available()==False` → `nvidia-smi` → check driver ≥525 → reinstall wheel cu12x khớp driver (cu124 → cu121/cu126) → chạy lại verify. Disk < 8GB → dọn trước khi tải wheel. KHÔNG code tiếp khi gate này FAIL (CPU smoke test chỉ để verify logic data, không thay GPU cho M3+).

**Demo (phút đầu M1 — GATE, không demo được thì không code tiếp):** terminal chụp `GPU OK: Quadro T1200 | torch 2.x+cu1xx | VRAM 4GB | matmul 0.3s`. Cuối M1: in 3 cửa sổ 256 ký tự decode từ train.bin + bảng thống kê (vocab 65, train/val bytes đúng 2.0/0.22MB, roundtrip PASS) + histogram tần suất ký tự. Demo đối tượng không kỹ thuật: "đây là 100 ký tự đầu dữ liệu Shakespeare thật". Kết thúc milestone: `git commit` + danh sách artifact (env_report.txt, PNG histogram, test log).

---

### Milestone 2: Transformer model từ zero (Bigram → Attention → GPT)

**Goal:** Viết tay toàn bộ kiến trúc GPT và **chứng minh nó đúng về mặt toán học** trước khi train dài. Triết lý: baseline trước, phức tạp sau; viết tay trước, đối chiếu nanoGPT SAU.

**Deliverables:**
- (a) `BigramLanguageModel` baseline + đo val loss trên cùng eval_iters (config cố định để reproduce: 1000 iter, lr 1e-2, batch 32, eval_iters 200, seed 1337) → ghi con số thực đo được làm mốc
- (b) `CausalSelfAttention` thủ công bằng nn.Linear + softmax + causal mask (tril); trả attention weights qua `return_weights=True` hoặc `register_forward_hook` để vẽ heatmap
- (c) MultiHeadAttention + MLP (4x, GELU) + Residual + LayerNorm **pre-LN**
- (d) Block: `x + attn(ln1(x))`, `x + mlp(ln2(x))`
- (e) `model.py`: GPTConfig dataclass, GPT đầy đủ: token+pos embedding, n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2, LM head weight-tied, init GPT-2 (std 0.02, residual scale 1/sqrt(2*n_layer)); forward trả (logits, loss); shortcut inference (chỉ vị trí cuối)
- `generate(idx, max_new_tokens, temperature, top_k)` cơ bản
- **`train_min.py` (≤50 dòng)**: 1 batch, Adam, in loss — dùng cho overfit-test và demo heatmap-sau-khi-train
- Heatmap attention: imshow row 0 layer 0 head 0 — tam giác dưới **bao gồm đường chéo**, zero tuyệt đối phía trên (strictly-zero above diagonal; "tam giác dưới nghiêm ngặt" nghĩa là tam giác dưới có đường chéo, KHÔNG phải loại bỏ self-attention)
- Unit test (pytest): shape (B,T,V); **causal perturbation test** (đổi token tương lai → logits vị trí trước KHÔNG đổi); param count; 100 fwd/bwd không NaN (batch=4, T=64, seed cố định); row softmax sum=1; generate smoke test (50 token, không crash, ids ∈ [0,65), cùng seed → deterministic)
- Overfit 1 batch: **dropout=0** (override config), loss < 0.5 trong ≤200 step

**Success Criteria:**
- `python -m pytest tests/ -q` → PASS
- Bigram val loss ≈ **2.5–2.6** — đây là **entropy thực nghiệm của phân bố ký tự Shakespeare sau khi train**, KHÔNG phải ln(65). Uniform floor = **ln(65) ≈ 4.17**. (Chạy bigram 1 lần rồi paste con số thực làm mốc — đúng triết lý tự xác minh.)
- GPT forward trả logits (B, T, 65); tổng tham số ≈ 10.65M ± 5% (đã verify ~10.7M tied-weight — trong band)
- Init loss ≈ ln(65) ≈ **4.17 ± 0.1** (nới từ ±0.05 — pre-LN + std 0.02 thường land 4.2–4.25)
- Causal perturbation test PASS; heatmap cấu trúc tam giác đúng (phía trên đường chéo = 0); mỗi row softmax sum = 1
- Overfit 1 batch (dropout=0): train loss < 0.5 sau ≤200 step
- 100 forward/backward steps không NaN, gradient norm hữu hạn
- **Đọc LLM Ch3 xong phần attention trước khi viết CausalSelfAttention** (2–3h, có fallback: nếu sách chưa kịp, viết theo plan rồi đối chiếu nanoGPT SAU khi tự viết xong + tóm tắt 1 trang shape (B,T,D)→(B,head,T,T))

**Time:** 3–4 ngày (~10–14 giờ — gồm ~2–3h đọc LLM Ch3; cao hơn bản gốc vì learner chưa đọc sách)

**Resources:**
- Chỉ PyTorch + matplotlib + pytest (đã có từ M1)
- Đối chiếu nanoGPT `model.py` — đọc SAU KHI tự viết xong từng phần
- Sách: LLM Ch3 (đọc trước khi viết attention), ML Ch11 (init/pre-LN)
- Không dataset mới — dùng bin đã có ở M1

**Pitfalls to Avoid:**
- Quên causal mask → model "cheat" nhìn tương lai, val loss đẹp giả nhưng generation lộ — luôn visualize heatmap
- Quên scale 1/sqrt(d_k) → softmax bão hòa
- Không dùng pre-LN → training unstable với n_layer ≥ 6
- Positional embedding quên chiều T hoặc crop khi generate vượt block_size
- Dropout quá cao với dataset tiny; **overfit test PHẢI chạy dropout=0** nếu không gate <0.5 sẽ fail oan
- Confound bigram vs transformer — luôn so trên cùng eval_iters, cùng seed
- Copy nanoGPT rồi "hiểu" giả — viết tay trước, đối chiếu sau
- **Kẹt >2h ở shape/mask:** dừng, vẽ attention T=4 d_k=2 trên giấy, rồi đối chiếu nanoGPT cho ĐÚNG function đó, viết postmortem bug — không kẹt vô hạn, không copy cả file

**Demo (3 panel chứng minh toán học TRƯỚC khi train dài):**
1. Bảng tham số từng module tổng ≈ 10.65M
2. In "init loss 4.17 ≈ ln(65)" + causal test PASS/FAIL
3. Heatmap attention layer 0 head 0 — tam giác dưới đúng
Demo "wow" đầu tiên: đặt cạnh nhau sample bigram (val ~2.5, "rác có cấu trúc") vs sample GPT chưa train; và sau **500 iter qua train_min.py** heatmap xuất hiện cấu trúc attention nearby. 5 phút, artifact: 1 PNG heatmap + 1 bảng log + 1 trang tóm tắt shape attention.

---

### Milestone 3: Training loop đầy đủ + kiểm chứng hội tụ

**Goal:** Viết `train.py` đúng và chứng minh gradient/optimizer hoạt động trước bất kỳ run dài nào. **Ranh giới rõ: M3 = loop + overfit gate + resume test + 1000-iter smoke run. KHÔNG launch full 5000-iter ở M3 (đó là sở hữu của M4).**

**Deliverables:**
- `train.py`:
  - Config-as-Python-file (exec vào namespace); **CLI override** cho các key hay sweep (`--learning-rate --dropout --n-layer --block-size --seed --max-iters`) — cần cho M5
  - `get_lr(t)`: warmup 100 iters + cosine decay về min_lr=1e-4; **`lr_decay_iters = max_iters`** (không để mặc định 600000 của nanoGPT — nếu không 5000 iter gần như không decay)
  - `configure_optimizers`: AdamW (lr=1e-3, betas 0.9/0.99, weight_decay 0.1 **chỉ áp cho param 2D** — bias/LayerNorm không decay)
  - Gradient clipping 1.0; gradient_accumulation_steps giữ effective batch 64 (batch 32 × accum 2); `zero_grad(set_to_none=True)`; loss chia cho accumulation steps
  - `estimate_loss()`: `model.eval()` + `torch.no_grad()`, trung bình eval_iters=200 batch → train/val loss không noise
  - Checkpoint `{model, optimizer, iter, best_val_loss, config}` mỗi eval_interval=250; **lưu ckpt tại iter 0** (`baseline.pt`) cho demo before/after ở M4; policy: giữ best-val + latest 3, xóa intermediate (~130MB/ckpt → kiểm disk ≥2GB)
  - `get_lr` dùng **iter global** sau resume (không phải iter local) — resume mới đúng quỹ đạo cosine
  - Log tokens/sec + grad norm + peak VRAM (`torch.cuda.max_memory_allocated`) ra stdout + CSV: (iter, train_loss, val_loss, lr, ms/iter, peak_vram)
  - Seed cố định (torch/np/python); `--compile=False` mặc định
- `config/train_shakespeare_char.py`: batch 32 + grad_accum 2 (effective 64), block 256, 6L/6H/384d, max_iters 5000, dropout 0.2
- Script matplotlib vẽ loss curve từ CSV
- Test hồi quy: overfit 1 batch (dropout=0) loss < 0.1 trong ≤300 step
- Test resume: train N → save → load → iter/lr/best_val_loss continuity; eval loss trước/sau resume lệch < 1e-4 (hoặc bật deterministic nếu muốn exact)
- Pre-run checklist file: cắm nguồn, đóng app chiếm GPU, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, disk ≥2GB, pytest PASS

**Success Criteria:**
- `python -m pytest tests/ -q` → PASS
- Overfit 1 batch (dropout=0): train loss < 0.1 trong ≤300 step — **GATE cứng, không được launch run dài khi gate này FAIL**
- Loss giảm từ ~4.17 xuống < 2.6 trong 1000 iter đầu (soft gate — trên T1200 có thể chỉ về 2.3–2.6 tùy seed); vượt mốc bigram đã đo (≈2.5) trong vài trăm đến ~1000 iter
- Không NaN/loss spike toàn run; peak VRAM < 3.8GB
- Checkpoint save → load → eval loss khớp (sai số < 1e-4); resume in đúng iter/lr (global iter)
- Train/val gap ≈ 0.05–0.15 (bình thường với 1MB data); eval luôn ở model.eval()
- loss.csv + PNG curve tồn tại; tokens/sec ổn định ±10% sau step 100
- Đo tokens/sec thực tại ~iter 50–100 → **extrapolate ETA full 5000 iter** ghi vào log, dùng con số này chốt wall-clock cho M4 (xóa mọi đoán 20–45 phút hay ≤30 phút)
- **Demo fallback:** nếu 1000-iter smoke chưa kịp xong thì overfit live + curve 1000 iter vẫn là demo đủ

**Time:** 1–2 ngày (~5–8 giờ coding) + ~30–60 phút GPU (1000-iter smoke)

**Resources:**
- PyTorch + numpy + matplotlib + pytest (đã có)
- Checkpoint vào `out-shakespeare-char/`
- Không wandb (CSV/stdout — tránh login wall, giữ offline)
- Đối chiếu nanoGPT `config/train_shakespeare_char.py` để so hyperparameter

**Pitfalls to Avoid:**
- Quên `optimizer.zero_grad()` hoặc không `set_to_none=True` → grad tích lũy, loss không giảm (bug #1 người viết loop lần đầu)
- Quên `model.eval()` + `no_grad` khi estimate_loss → dropout bật, VRAM tăng, val sai lệch
- LR quá cao (1e-2) gây spike; warmup quá ngắn → NaN đầu; **LR sai khi đổi effective batch** — giữ batch hiệu dụng 64 bằng accumulation
- Weight decay áp cho bias/LayerNorm → sai configure_optimizers
- **AMP:** `scaler.unscale_(optimizer)` PHẢI chạy TRƯỚC `clip_grad_norm_`; backward nằm NGOÀI autocast; loss chia cho accumulation steps (lưu ý: AMP chính thức vào M4 — M3 chạy fp32 trước cho loop đúng)
- Không checkpoint định kỳ → laptop sleep mất run; save config vào ckpt nếu không sample.py không rebuild model được
- Chỉ nhìn train loss — kết luận "tốt" phải dựa trên val loss + eval_iters ≥ 100
- Quên `lr_decay_iters = max_iters`
- **Playbook khi gate fail:** overfit không <0.1 sau 300 step → checklist: zero_grad? y-shift đúng? LR? dropout đang bật? grad norm bao nhiêu? (in loss mỗi 10 iter); NaN → warmup/lr/clipping; loss kẹt >3 sau 1000 iter → giảm lr, check data shift

**Demo (cao năng lượng nhất):**
1. 60 giây overfit-1-batch live, loss sụp từ 4.2 xuống < 0.1 trên terminal — chứng minh loop + gradient trước mọi run dài
2. Stream log thật `iter 500: train 2.31, val 2.35, lr 9.8e-4` + loss curve cập nhật mỗi eval_interval
3. Demo checkpoint resume live: save → kill process → resume → loss/lr tiếp tục đúng quỹ đạo (bằng chứng chống laptop sleep)
4. Ghi lại 30 giây lúc loss vượt mốc bigram đã đo
Kết thúc M3: curve 1000 iter + ETA wall-clock cho M4 (full run 1.48/1.47 là của M4, không hứa ở M3).

---

### Milestone 4: Sampling + Full training run + tối ưu performance T1200

**Goal:** Sample đúng, launch **duy nhất 1 lần** full 5000-iter (fp32), benchmark AMP, thu tiền demo before/after.

**Deliverables:**
- `sample.py`: `--out_dir --prompt --temperature --top_k --max_new_tokens --seed`; load ckpt (`map_location='cpu'`) + meta.pkl; encode prompt "ROMEO:"; autoregressive decode; **crop context theo block_size**; `model.eval()` + `torch.inference_mode()`; **seed cố định** (torch.manual_seed); mặc định load **best-val ckpt**
- `samples.md`: 3 sample temperature 0.3/0.8/1.2 đặt cạnh nhau; kèm sample temperature=0 (argmax)
- Lớp AMP: `torch.amp.autocast('cuda', float16)` + `torch.amp.GradScaler('cuda')` (API MỚI, không `torch.cuda.amp.*` đã deprecated); backward NGOÀI autocast; `scaler.unscale_()` trước clip
- **AMP eval protocol (định nghĩa rõ):** save 1 ckpt, eval CÙNG ckpt CÙNG eval_iters=200 với seed cố định 2 lần (fp32 vs autocast fp16) → so val loss; KHÔNG train 2 lần. Tokens/sec chỉ tính từ iter 50 trở đi (loại warmup allocator)
- Sweep batch 16/32/64 tìm knee 4GB; `benchmark.md`: batch sweep, fp32 vs AMP, peak VRAM trước/sau
- **Launch full 5000-iter run fp32** (sở hữu duy nhất của M4): ckpt best-val + loss curve PNG (train+val, annotate warmup/decay) + log tokens/sec; ETA = 5000 × (tokens/iter) / (tok/s đo được ở M3)
- Checkpoint round-trip test: save tại N, reload, eval loss khớp pre-save
- Nếu làm AMP end-to-end train: ghi rõ đây là run thứ 2, +1–2.5h GPU vào estimate

**Success Criteria:**
- `sample.py` không crash ở temperature 0.8/1.0; temperature=0 deterministic (cùng prompt + seed 2 lần → text identical); crop context đúng → không position index out of range
- Text sinh: **≥95% ký tự thuộc vocab**, không vòng lặp 20+ ký tự, ≥2 phrase Shakespeare điển hình ("the ", "king ", "\n") trên 500 token (proxy đo được thay vì chỉ "có cấu trúc")
- AMP val loss khớp fp32 **± 0.02** (protocol cùng ckpt); nếu lệch >0.02 → chạy 200-iter A/B, check loss scaling, ghi root cause trước khi chấp nhận
- Tokens/sec AMP tăng — **mục tiêu ≥1.3x, stretch ≥1.5x** (T1200 model nhỏ, launch overhead lớn — nếu <1.3x vẫn ghi số vào benchmark.md và giải thích, không coi là fail); peak VRAM < 3.8GB ở batch 32+accum 2
- **Full 5000 iter hoàn thành ≤ 2.5 giờ wall-clock trên T1200** (một ngưỡng duy nhất; xoá mọi "≤30 phút" — số đó chỉ là tham chiếu A100 ~3 phút); không OOM; **best val ≤ 1.7** (target) / **≤ 1.55 là stretch**; nếu > 1.7 → chạy diagnostic (config khớp nanoGPT? init loss đúng? overfit gate pass?) rồi ghi rõ, fail thật nếu >1.9 hoặc divergence
- Train loss < 1.6, val loss < 1.7; train-val gap < 0.2; curve mượt (không spike >0.3 giữa 2 eval liên tiếp)
- Sample iter 0 (từ `baseline.pt` đã lưu ở M3) vs best ckpt khác biệt rõ rêt — before/after là headline
- **Contingency (chốt TRƯỚC khi launch):** nếu dự kiến >2.5–3h hoặc laptop nóng throttle → fallback max_iters=3000, target val ≤1.8, ghi rõ vào plan trước khi chạy (không đổi goal mid-run)

**Time:** 0.5 ngày sampling (~2–3h) + 1–2 ngày full run & benchmark (~5–8h coding; GPU busy 1–2.5h fp32, +1–2.5h nếu train AMP thật)

**Resources:**
- Checkpoint M3 + `baseline.pt` (iter 0) + meta.pkl
- PyTorch 2.x (torch.amp API), nvidia-smi, matplotlib
- samples.md, benchmark.md; tắt app khác chiếm GPU; cắm nguồn

**Pitfalls to Avoid:**
- Sampling khi model còn `train()` mode → dropout nhiễu output; quên `torch.inference_mode()` → autograd graph chiếm VRAM
- Temperature chia 0; **áp temperature TRÊN raw logits TRƯỚC softmax** (không phải sau softmax); top_k cắt hết ký tự hiếm → repetitive
- Sai AMP API cũ (`torch.cuda.amp.*` deprecated) → `torch.amp.autocast('cuda')` / `GradScaler('cuda')`; backward NGOÀI autocast; `scaler.step/update` đúng chuỗi
- Chọn ckpt "latest" thay vì best-val; out_dir sai → sample nhầm ckpt
- `torch.compile` lần đầu có thể fail trên Turing/driver cũ → `--compile=False` trước; prefix `_orig_mod.` khi load ckpt
- Kỳ vọng wall-clock 3 phút kiểu A100 — T1200 cần 1–2.5 giờ; kỳ vọng val 1.47 chính xác — cùng config thì **val không phụ thuộc hardware** (hardware đổi wall-clock, không đổi hội tụ); cao hơn 1.47 thì do iters/config/AMP/seed, không "do GPU yếu"
- Laptop hết pin/nóng throttle → cắm nguồn, theo dõi nvidia-smi

**Demo (money shot):**
1. Terminal side-by-side sample iter-0 (rác) vs best ckpt cùng seed/prompt "ROMEO:" — khác biệt chất lượng CHÍNH là demo
2. 3 phiên bản temperature 0.3/0.8/1.2 cạnh nhau — bias-variance của sampling
3. Bảng benchmark `fp32: Xk tok/s, AMP: Yk tok/s (≥1.3x), VRAM ...` + clip nvidia-smi đang train
4. Full loss curve PNG annotate warmup/decay + dòng `A100: 3 min / 1.47 — T1200: ~1.5–2.5h / ≤1.7`
Quay screen 5 phút; artifact: 1 PNG curve + samples.md + benchmark.md.

---

### Milestone 5: Experimentation, ablation & báo cáo tổng kết

**Goal:** Biến project thành kết quả có đo lường: sweep có kỷ luật, ablation giải thích "tại sao", báo cáo 1 trang mọi claim trỏ về artifact.

**Deliverables:**
- `sweep_hyperparams.py`: dùng CLI override của train.py; mỗi run ghi CSV `{config, seed, best_val_loss, wall_time, tok_s, changed_param}`; **cùng eval_iters=200, cùng seed base (1337), 1 hyperparameter đổi/run, max_iters=1000**
- **Bảng sweep ≥4 run** (dropout 0/0.2, lr 3e-4/1e-3/3e-3, n_layer 2/4/6, block 128/256 — chọn ~5 config); mỗi run 1000 iter ≈ **15–30 phút** trên T1200 (không phải 5–15 phút); tổng GPU sweep ~1.5–2.5h
- Ghi rõ confound: sweep 1000-iter dùng cosine theo horizon 1000 → chỉ so KHÁC BIỆT TƯƠNG ĐỐI trong cùng sweep; **best val ≤1.55–1.6 lấy từ full run 5000 iter (M4), KHÔNG từ sweep** (sweep 1000 iter kỳ vọng ~1.7–1.9)
- **Protocol seed:** sweep 1 seed × N config (screening); **config thắng + 2–3 ablation chính chạy seed thứ 2** — claim quan trọng cần 2 seed, val lệch <0.05
- Bảng ablation ≥3 dòng (baseline vs no-warmup vs lr=3x vs bigram floor), mỗi dòng: val loss + 3 dòng sample; protocol: 1000 iter, seed 1337, eval_iters 200, cùng config base (no-warmup = warmup 0; lr 3x = 3e-3)
- Overlay loss curve nhiều run (1 PNG)
- README tiếng Việt: sơ đồ kiến trúc, giải thích từng quyết định (mọi số liệu đối chiếu nanoGPT ghi rõ precomputed vs self-run), map ML Ch4/11/15 + LLM Ch2/3
- (Tùy chọn, timebox ≤2h, chỉ khi core xong): `prepare_vi.py` + 1 sample tiếng Việt — corpus đã tải ở M1, `unicodedata.normalize("NFC", ...)`, dedupe/whitespace trước encode, roundtrip UTF-8 test
- `experiment_report.html` (1 trang) cho demo cuối khóa
- Mỗi insight là 1 câu "đổi A → val đổi từ x đến y" trỏ vào CSV/PNG

**Success Criteria:**
- Bảng sweep ≥4 run, seed cố định, chỉ đổi 1 hyperparameter/run; **≥2 insight thực** (mỗi insight ≥2 seed cho claim chính, val lệch <0.05), mỗi insight kèm số trỏ về artifact
- **Best val (full run M4) ≤ 1.7 (hard), stretch ≤ 1.55–1.6**; sweep chỉ để RANK config tương đối (bar riêng: best 1000-iter sweep ≤ 1.9)
- 1 câu conclusion chọn config tốt nhất kèm lý do + số liệu
- Ablation chứng minh "tại sao": no-warmup spike/NaN, lr cao divergence, bigram floor ≈ giá trị đã đo — có số + sample
- Mọi claim trỏ về PNG/CSV/log đã lưu; README ghi cả precomputed vs self-run
- Tổng thời gian dự án **35–45 giờ** (khớp sum các milestone — sửa tiêu chí 15–25 giờ sai của bản gốc)
- (Tùy chọn) Pipeline tiếng Việt chạy được, sample không mojibake
- Nếu làm tiếng Việt: vocab đo thực tế sau prepare (kỳ vọng 150–250 với NFC)

**Time:** 2–3 ngày (~8–12 giờ coding + ~1.5–3 giờ GPU) — stretch tiếng Việt +2h

**Resources:**
- Checkpoint + config đã có; GPU T1200 (mỗi run 1000 iter ≈ 15–30 phút)
- matplotlib overlay; corpus tiếng Việt (đã download ở M1)
- Đối chiếu cuối: README nanoGPT (val ~1.47 A100) làm bằng chứng đạt chuẩn
- Sách ML Ch4/11/15, LLM Ch2/3 để viết phần "tại sao"

**Pitfalls to Avoid:**
- Sweep quá lớn trên GPU yếu → 1000 iter/run; đổi 2 hyperparameter 1 lúc → confound
- Chỉ nhìn train loss (phải so val); eval_iters quá nhỏ → noise; không cố định seed
- Kết luận từ 1 run — cần tối thiểu 2 seed cho claim quan trọng
- Nhầm "loss thấp = model tốt" — phải kèm sample; overfit trên 1MB data là BÌNH THƯỜNG, đừng thêm dropout để "fix"
- Scope creep: OpenWebText/GPT-2 124M (cần 8×A100) — out of scope tuyệt đối trên 4GB + offline
- Tiếng Việt: không NFC/UTF-8 → vocab sai; timebox 2h, nếu vượt thì skip và ghi "future work"
- Đổi n_layer giữ nguyên lr → confound capacity/lr — ghi chú known confound trong report
- "Sau M0" → viết lại là **"sau M1"** (không có M0 trong plan)

**Demo (kết thúc khóa 10–15 phút):**
1. 1 artifact/report trang duy nhất: bảng hyperparameter sweep + overlay loss curve + 2 đoạn sample khác config + bảng ablation 3 dòng
2. Câu conclusion 1 đoạn "tại sao config tốt nhất thắng" trỏ vào số liệu
3. (Nếu làm) sample Truyện Kiều — demo mạnh nhất cho learner Việt
4. Slide đóng: bảng {bigram ≈ 2.5 (đo được), ablation, full model 1.5–1.7, params, wall time} + 1 câu "attention + depth mua được ~1 nat so với bigram" — mỗi claim trỏ về PNG/CSV/log

---

## Key Success Factors

1. **GATE sớm, fail-fast:** verify.py (M1) và overfit-1-batch dropout=0 (M2 <0.5/200, M3 <0.1/300) chặn 2 dạng thất bại tốn thời gian nhất: sai môi trường, loop sai gradient. Không pass gate thì không code/run tiếp.
2. **Mọi số liệu tự chạy xác minh, tuyệt đối đúng mặt toán:** ln(65) ≈ 4.17 (uniform/init floor); bigram ≈ 2.5–2.6 là **entropy thực nghiệm**, không phải ln(65); file uint16 = 2.0MB/0.22MB; params ~10.7M ±5%. Sửa mọi số sai ở bản plan gốc TRƯỚC khi execute.
3. **Nhất quán wall-clock:** full 5000 iter trên T1200 = **1–2.5 giờ** (một con số duy nhất); ETA suy từ tokens/sec đo được ở M3, không đoán. Tổng dự án 35–45 giờ.
4. **Ownership rõ:** M3 = loop + gates + 1000-iter smoke; M4 = duy nhất full 5000-iter + sampling + AMP; không trùng, không bỏ sót.
5. **Hardware đúng:** Turing sm_75 không có bf16 → fp16+GradScaler; effective batch 64 = 32×accum 2; peak VRAM <3.8GB đo bằng `max_memory_allocated()`; `torch.amp` API mới.
6. **Viết tay trước, đối chiếu nanoGPT sau** (có time-box kẹt 2h → peek đúng function đó + postmortem). Đọc LLM Ch2/3, ML Ch4/11/15 song song, không chặn code, nhưng Ch3 trước phần attention M2.
7. **Offline-first:** download torch wheel + tiny-shakespeare (+ corpus Việt) 1 lần, requirements.txt pin, offline check ở M1. Không wandb.
8. **Mỗi claim trỏ về artifact** (PNG/CSV/log/samples.md/benchmark.md) — kỷ luật xuyên suốt từ M1, không chỉ M5.
9. **Kỷ luật experiment:** 1 hyperparameter/run, seed cố định, 2 seed cho claim quan trọng, val loss chứ không chỉ train loss, kèm sample chất lượng.
10. **Contingency chốt trước khi launch:** fallback batch 16×accum 4 nếu OOM; max_iters 3000 nếu run >2.5–3h; playbook cho từng gate fail — không đổi goal mid-run.

---

## Common Pitfalls

**Môi trường & data:**
- Cài torch CPU-only nhầm (phải dùng wheel cu12x + verify ngay)
- Trộn train/val theo token (leakage) → contiguous 90/10
- y ≠ x[1:] → model học identity, loss không xuống
- Encode bytes thay vì char (vocab 256 sai mục tiêu)
- Re-download mỗi lần; sai kích thước file do nhầm dtype (uint16 ≈ 2.0MB/0.22MB)
- Gate "VRAM free ≥3.5GB" flaky → đo peak allocated lúc train

**Model & math:**
- Quên causal mask (val đẹp giả, generation lộ) — luôn heatmap + causal perturbation test
- Quên scale 1/√d_k; quên pre-LN (unstable n_layer≥6)
- Gán nhãn ln(65) cho bigram 2.56 — SAI, ln(65)=4.17
- Overfit test với dropout=0.2 → fail oan
- Heatmap "tam giác dưới nghiêm ngặt" hiểu sai — phải có đường chéo (self-attention), zero phía trên

**Training loop:**
- Quên zero_grad/set_to_none → grad tích lũy
- Quên model.eval()+no_grad ở estimate_loss
- Quên lr_decay_iters = max_iters
- Weight decay áp cho bias/LayerNorm
- Resume dùng iter local thay vì global → sai quỹ đạo cosine
- Chỉ nhìn train loss

**AMP & sampling (M4):**
- `scaler.unscale_()` phải TRƯỚC clip; backward NGOÀI autocast
- API `torch.cuda.amp.*` deprecated → `torch.amp.*`
- Temperature chia 0; áp temperature SAU softmax (sai — phải trên raw logits TRƯỚC softmax)
- Sampling khi model còn train mode; quên inference_mode; không crop context
- Chọn latest ckpt thay vì best-val; thiếu seed → không reproduce

**Kế hoạch & process:**
- Tin wall-clock A100 (3 phút) hay "≤30 phút" — trên T1200 là 1–2.5 giờ
- Đổi 2 hyperparameter 1 lúc; kết luận từ 1 run; confound LR schedule giữa các run sweep 1000-iter
- Scope creep OpenWebText/GPT-124M; corpus Việt nuốt thời gian nếu không timebox
- Laptop sleep giữa run dài → checkpoint định kỳ + resume test + cắm nguồn
- Copy nanoGPT rồi "hiểu" giả — mất bài học cốt lõi