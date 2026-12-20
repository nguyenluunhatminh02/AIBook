# 02 - Câu hỏi phỏng vấn AI Engineer: Deep Learning

Deep Learning là lớp nền tảng của gần như mọi hệ thống AI hiện đại — từ model vision trong production đến transformer đằng sau các trợ lý LLM. Trong phỏng vấn AI Engineer 2026, nhà tuyển dụng không chỉ kiểm tra bạn có biết "Adam là gì" mà kiểm tra bạn có hiểu sâu cơ chế (gradient, attention, normalization) và biết chọn đúng công cụ khi model gặp vấn đề thực tế. Bộ câu hỏi này bao gồm tối ưu hóa, regularization, kiến trúc transformer và các tình huống lỗi thường gặp trong huấn luyện.

## Câu hỏi 1 — SGD, Momentum, Adam và AdamW khác nhau thế nào? (đánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn hãy so sánh các optimizer SGD, SGD + Momentum, Adam và AdamW. Khi nào chọn cái nào?

**Tình huống:** Team bạn vừa migrate một model CNN từ SGD truyền thống sang Adam để huấn luyện nhanh hơn. Kết quả train loss giảm nhanh hẳn nhưng val accuracy lại thấp hơn 1.5% so với trước. Bạn cần giải thích vì sao và quyết định có giữ Adam hay quay lại SGD.

**Điểm nhà phỏng vấn mong đợi:**
- Nêu được cập nhật trọng số của từng optimizer: SGD, Momentum (ma trượt gradient), Adam (moment bậc 1 + bậc 2), AdamW (tách weight decay khỏi L2 regularization)
- Hiểu Adam kết hợp Momentum + RMSProp: tự điều chỉnh learning rate theo từng tham số qua m và v
- Biết AdamW sửa lỗi của Adam khi áp dụng weight decay (decay được áp trực tiếp lên trọng số, không phụ thuộc v)
- Giải thích được trade-off: Adam hội tụ nhanh nhưng có thể generalize kém hơn SGD + momentum + scheduler trên nhiều bài toán vision
- Đề cập learning rate và siêu tham số: β1 ≈ 0.9, β2 ≈ 0.999, ε ≈ 1e-8, lr mặc định 1e-3

**Gợi ý trả lời:**
- **SGD:** `θ ← θ − lr · g`, hội tụ chậm nhưng generalize tốt, cần lr schedule
- **Momentum:** `v ← βv + g`, `θ ← θ − lr · v` (β ≈ 0.9) — trượt qua vùng local min nhỏ, ổn định hơn
- **Adam:** `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`, bias-correction `m̂`, `v̂`, cập nhật `θ ← θ − lr · m̂/(√v̂ + ε)` — lr "hiệu dụng" khác nhau cho từng tham số
- **AdamW:** `θ ← θ − lr · (m̂/(√v̂ + ε) + λθ)` — weight decay λ tách riêng, chuẩn hóa hơn Adam + L2
- Chọn: Adam/AdamW cho transformer, LLM, fine-tune nhanh; SGD+momentum+cosine schedule cho vision cổ điển khi muốn generalize tốt nhất

**Câu hỏi follow-up:**
1. Vì sao weight decay trong Adam (thêm L2 vào loss) lại không tương đương weight decay "đúng" như trong AdamW?
2. Khi nào bạn dùng SGD thay vì Adam cho fine-tuning một pretrained model?

**Dấu hiệu yếu (common wrong answers):**
- Nói "Adam luôn tốt hơn SGD vì adaptive lr" — bỏ qua trade-off generalization và không giải thích được case val accuracy giảm trong tình huống
- Trộn lẫn công thức momentum và Adam, hoặc quên bias-correction trong Adam

## Câu hỏi 2 — Learning rate schedule: warmup, cosine, cyclical (đánh giá độ khó: 2 sao)

**Câu hỏi:** Giải thích warmup, cosine decay và cyclical learning rate. Trong tình huống nào áp dụng từng loại?

**Tình huống:** Bạn huấn luyện lại một transformer 12 layer với batch size 4096, lr cố định 5e-4 từ đầu. Epoch 2 loss bắt đầu nhảy loạn (từ 2.8 lên 6.5 rồi hạ về 3.1), gradient norm dao động 10–50 lần so với baseline. Sếp yêu cầu bạn sửa chiến lược lr trong 30 phút.

**Điểm nhà phỏng vấn mong đợi:**
- Nhận ra vấn đề: lr quá lớn ngay từ đầu khi trọng số random → gradient lớn, cần warmup
- Mô tả warmup: tăng linear lr từ 0 (hoặc nhỏ) lên peak trong N step đầu
- Cosine decay: giảm lr theo hàm cosine từ peak về floor (hoặc 0) qua toàn bộ training
- Cyclical: lr dao động giữa min và max theo chu kỳ (đẩy model thoát local min, thường kết hợp với large-batch training)
- Đề cập bước: linear warmup + cosine decay là mặc định của hầu hết LLM/huge-model training

**Gợi ý trả lời:**
- **Warmup:** `lr(t) = lr_peak · t / T_warm` cho t < T_warm — ổn định Adam (đặc biệt v chưa hội tụ) và các layer đầu khi trọng số random
- **Cosine decay:** `lr(t) = lr_min + 0.5(lr_peak − lr_min)(1 + cos(π·t/T))` — hạ dần để fine-tune vào optimum
- **Cyclical:** `lr` dao động [lr_min, lr_max] theo vòng tam giác/cosine — dùng khi batch lớn, muốn khám phá loss landscape
- Khi nào: warmup gần như luôn cần cho transformer/Adam; cosine là mặc định cho long-run; cyclical cho large-batch SGD khi dataset nhỏ
- Tín hiệu điều chỉnh: loss nhảy loạn → giảm peak lr + thêm warmup; loss plateau quá sớm → tăng lr floor hoặc dùng cyclical

**Câu hỏi follow-up:**
1. Batch size tăng gấp đôi thì peak lr nên đổi thế nào (linear scaling rule)? Vào lúc nào linear scaling rule hết hiệu lực?
2. Nếu chỉ được sửa 1 siêu tham số trong tình huống trên, bạn sửa gì trước — lr peak hay số bước warmup? Vì sao?

**Dấu hiệu yếu:**
- Chỉ nhớ tên mà không nêu được công thức hoặc ý nghĩa (warmup "cho model quen", không giải thích gradient/optimizer state)
- Đề xuất tăng lr lên khi loss nhảy loạn — ngược với xử lý đúng

## Câu hỏi 3 — Vanishing và exploding gradient: chẩn đoán và chữa (đánh giá độ khó: 2 sao)

**Câu hỏi:** Gradient biến mất (vanishing) và gradient nổ (exploding) khác nhau thế nào? Làm sao phát hiện và xử lý?

**Tình huống:** Model MLP 20 layer của bạn huấn luyện trên 50k mẫu: 5 layer đầu gần như không thay đổi (trọng số đổi < 1e-6 sau 10 epoch), loss dừng ở 0.94 (baseline tốt nhất 0.61). Đổi sang kiến trúc 5 layer thì loss về 0.63. Bạn cần giải thích hiện tượng và đề xuất phương án cho mô hình sâu.

**Điểm nhà phỏng vấn mong đợi:**
- Cơ chế: tích chuỗi đạo hàm qua các layer → sai lệch gradient theo chiều sâu (hơn bội hoặc về 0)
- Triệu chứng vanishing: gradient → 0, layer gần input không học, loss plateau; exploding: gradient lớn, loss NaN/nhảy loạn
- Chẩn đoán: log gradient norm theo layer; histogram trọng số; so sánh |grad| layer đầu vs layer cuối
- Xử lý vanishing: ReLU/leaky ReLU (thay sigmoid/tanh), residual connections (skip), normalization (BN/LN), init đúng (He/Xavier), LSTM/GRU cho RNN
- Xử lý exploding: gradient clipping (ví dụ clip norm 1.0), lr nhỏ hơn, init cẩn thận hơn

**Gợi ý trả lời:**
- **Vanishing:** sigmoid/tanh có derivative ≤ 0.25/1 → tích chuỗi đạo hàm chạy qua các activation (không phải giữa các trọng số, vì W₁ và W_n là tham số độc lập): `∂L/∂h_n · ∂h_n/∂h_{n-1} · ... · ∂h_1/∂W₁` → hệ số nhân < 1
- **Exploding:** hệ số nhân > 1, thường gặp với RNN hoặc lr quá lớn; triệu chứng: loss → NaN
- **Chẩn đoán nhanh:** in `grad.norm()` từng block sau bước backward đầu tiên
- **Fix chuẩn:** init He (ReLU) / Xavier (tanh), residual `x + F(x)`, BatchNorm/LayerNorm, gradient clipping `g ← g · min(1, c/‖g‖)`, kiến trúc block (DenseNet, Transformer)
- Lưu ý: transformer + LayerNorm + residual gần như loại bỏ vấn đề này, nhưng model tự viết từ đầu vẫn dễ mắc

**Câu hỏi follow-up:**
1. Vì sao ResNet có thể huấn luyện hàng trăm layer còn MLP thường không?
2. Gradient clipping có phải là "chữa tận gốc" exploding gradient không? Nó có che giấu vấn đề nào khác không?

**Dấu hiệu yếu:**
- Chỉ nói "dùng ReLU" mà không nhắc residual/normalization/init — thiếu bức tranh toàn cảnh
- Không phân biệt được vanishing vs exploding qua tín hiệu quan sát (loss NaN vs plateau)

## Câu hỏi 4 — BatchNorm vs LayerNorm: chọn gì, khi nào (đánh giá độ khó: 2 sao)

**Câu hỏi:** So sánh BatchNorm và LayerNorm. Vì sao transformer dùng LayerNorm chứ không phải BatchNorm?

**Tình huống:** Bạn fine-tune một model CNN cho bài toán segmentation với batch size nhỏ (2 do GPU hạn chế). Độ ổn định của BN kém hẳn — train được nhưng val mIoU dao động ±4% giữa các lần chạy với seed khác nhau. Đổi sang GroupNorm hoặc LayerNorm thì mIoU ổn định hơn 2.5%.

**Điểm nhà phỏng vấn mong đợi:**
- BatchNorm chuẩn hóa theo batch (trên chiều N) cho từng feature; LayerNorm chuẩn hóa theo feature cho từng sample
- BN phụ thuộc batch size và statistics trong train/inference (running mean/var); LN không phụ thuộc batch → ổn định với batch nhỏ
- Vì sao transformer chọn LN: sequence là "batch" tự nhiên, batch size biến thiên khi inference; LN tính trên embedding dimension
- Biết các biến thể: GroupNorm, InstanceNorm; vị trí pre-norm vs post-norm trong transformer
- Hiểu tác dụng: chuẩn hóa giúp phân phối đầu vào các layer ổn định, cho phép lr lớn hơn, tránh internal covariate shift

**Gợi ý trả lời:**
- **BatchNorm:** `μ_B, σ²_B` trên axis (N, H, W) → normalize từng channel; inference dùng running stats. Nhạy batch size nhỏ; cần eval mode đúng (không nhầm BN khi batch=1)
- **LayerNorm:** `μ, σ²` trên axis (C,) cho mỗi token/sample → không cần batch; phù hợp transformer, NLP, batch size 1
- **Khi nào BN:** vision với batch lớn (≥ 16–32) trên GPU; **LN/GN:** batch nhỏ, RNN/transformer, sequence models
- Transformer: `LayerNorm(x + Sublayer(x))` (post-norm) hoặc `x + Sublayer(LayerNorm(x))` (pre-norm — ổn định training sâu hơn, được dùng phổ biến trong LLM)
- Câu hỏi tình huống: BN với batch=2 → variance ước lượng sai → jitter → đổi LN/GN là đúng hướng

**Câu hỏi follow-up:**
1. Pre-norm và post-norm khác nhau thế nào? Vì sao nhiều LLM hiện đại chọn pre-norm?
2. Khi inference batch size = 1, BN có hoạt động không? Vì sao?

**Dấu hiệu yếu:**
- Nói "LN tốt hơn BN" chung chung mà không gắn với batch size / architecture
- Không phân biệt được train mode vs eval mode của BN (running stats vs batch stats)

## Câu hỏi 5 — Dropout: cơ chế và cách dùng trong thời đại transformer (đánh giá độ khó: 1 sao)

**Câu hỏi:** Dropout hoạt động thế nào? Vì sao dropout rate cao không phải lúc nào cũng tốt? Bạn còn dùng dropout nhiều không với transformer?

**Tình huống:** Bạn train MLP 8 layer cho bài toán classification, thêm dropout 0.5 ở mọi layer như bài giảng cũ. Train accuracy: 78%, val accuracy: 76%. Sau đó giảm dropout còn 0.2 và thêm weight decay 1e-4, train: 89%, val: 87%. Sếp hỏi: tại sao dropout 0.5 lại "chặn" cả train accuracy?

**Điểm nhà phỏng vấn mong đợi:**
- Cơ chế: tắt ngẫu nhiên neuron với xác suất p, scaling 1/(1−p) khi train (inverted dropout) → ensemble các subnet, giảm overfitting
- Hiểu regularization: dropout quá mạnh khiến model không đủ capacity để fit cả train → cả train và val đều thấp (underfitting)
- Khi nào dùng: layer fully-connected lớn, data nhỏ; ít dùng hơn trong CNN sâu (thay bằng augmentation, weight decay); transformer dùng dropout cho attention weights và FFN (thường 0.1)
- Tương tác với các kỹ thuật khác: dropout + BN không lý tưởng (BN có variance riêng); dropout cần tắt khi eval
- Nêu được xác suất giữ neuron p và scaling tương ứng

**Gợi ý trả lời:**
- **Train:** `y = m ⊙ x / (1−p)`, `m ~ Bernoulli(1−p)` — kỳ vọng E[y] = x
- **Eval:** dùng toàn bộ neuron, không dropout
- **Quá mạnh:** p=0.5 cho mọi layer → capacity thực tế giảm mạnh → underfitting (case trong tình huống: train 78% bị chặn)
- **Transformer:** dropout tích phân vào multi-head attention (trên softmax) và FFN; giá trị 0.0–0.1; GPT/LLaMA-scale thì weight decay + data thường đủ, dropout ít hơn
- Thay thế hiện đại: augmentation, early stopping, weight decay, label smoothing — dropout không còn là "kỹ thuật duy nhất"

**Câu hỏi follow-up:**
1. Dropout có cùng tác dụng với weight decay không? Bạn kết hợp chúng thế nào?
2. Khi fine-tuning pretrained model, bạn bật hay tắt dropout? Vì sao?

**Dấu hiệu yếu:**
- Nói "dropout ngẫu nhiên tắt neuron" mà quên scaling 1/(1−p) → làm sai kỳ vọng kích hoạt
- Áp dụng p=0.5 cứng nhắc mọi nơi, không giải thích được train accuracy thấp

## Câu hỏi 6 — Weight initialization: He, Xavier, và vì sao cần (đánh giá độ khó: 2 sao)

**Câu hỏi:** Vì sao khởi tạo trọng số sai làm hỏng training ngay từ đầu? So sánh Xavier/Glorot và He init. Bạn chọn gì cho mạng ReLU?

**Tình huống:** Junior team bạn khởi tạo toàn bộ trọng số bằng `torch.randn(*W.shape) * 0.1` (phân phối chuẩn mean 0, std 0.1) cho mạng 15 layer ReLU. Kết quả: loss bằng log(num_classes) suốt 20 epoch, không giảm. Đổi sang He init (`kaiming_normal_`) thì loss giảm đúng như kỳ vọng. Bạn giải thích cho bạn ấy vì sao và cách chọn init theo activation.

**Điểm nhà phỏng vấn mong đợi:**
- Giữ variance của kích hoạt/gradient ổn định qua các layer: Var(a_l) ≈ Var(a_{l−1}) → không nhân/bội theo chiều sâu
- Xavier: `Var(W) = 1/fan_in` (hoặc 2/(fan_in+fan_out)) — tối ưu cho tanh/sigmoid (linear)
- He: `Var(W) = 2/fan_in` — bù cho ReLU "tắt" ~50% neuron
- Chọn theo activation: ReLU/LeakyReLU → He; tanh/sigmoid → Xavier; transformer thường dùng init chuẩn hóa (scaled: 0.02 hoặc theo 1/√d_model)
- Triệu chứng init sai: loss không giảm, gradient vanish/explode ngay epoch đầu, output gần như không phụ thuộc input

**Gợi ý trả lời:**
- **Vấn đề:** tích W₁W₂...W_L → nếu E‖W‖² ≠ 1, phương sai kích hoạt bung/thu về 0 theo depth
- **Xavier:** `W ~ N(0, 1/fan_in)` hoặc uniform `±√(6/(fan_in+fan_out))`
- **He:** `W ~ N(0, 2/fan_in)` — ReLU giữ half activations nên cần nhân 2
- **Bias:** thường init = 0; batch norm gamma=1, beta=0
- **Transformer/LLM:** init trọng số linear/embedding theo scale nhỏ (0.02) + scaling residual theo 1/√(2·n_layer)
- Checklist: init đúng → activation có std ổn định qua layer → gradient không biến mất

**Câu hỏi follow-up:**
1. Vì sao init std 0.1 cho mạng sâu ReLU lại làm gradient biến mất dù weight nhỏ?
2. Khi dùng LayerNorm ở mỗi block, init còn quan trọng không? Vì sao vẫn cần?

**Dấu hiệu yếu:**
- Chỉ nhớ "dùng He cho ReLU" mà không giải thích phương sai qua các layer
- Cho rằng init ảnh hưởng không nhiều vì "có optimizer tự điều chỉnh" — sai với các optimizer adaptive khi gradient ban đầu gần 0

## Câu hỏi 7 — Transformer và self-attention: O(n²) có phải vấn đề không? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Giải thích self-attention trong transformer. Tại sao độ phức tạp là O(n²)? Khi nào điều này trở thành bottleneck thật sự?

**Tình huống:** Service embedding của bạn xử lý tài liệu trung bình 800 token, nhưng batch có 5% documents dài 8.000 token. P99 latency tăng từ 120ms lên 900ms sau khi bạn bật full attention cho mọi document. Quản lý yêu cầu đưa P99 về dưới 300ms mà không cắt bỏ nội dung dài.

**Điểm nhà phỏng vấn mong đợi:**
- Nêu được attention: `Attention(Q,K,V) = softmax(QKᵀ/√d_k)V`
- O(n²) đến từ QKᵀ (n×n ma trận scores) và softmax trên từng row; thực tế còn O(n²·d) cho phần matmul
- Phân biệt chiều dài token n vs chiều ẩn d — bottleneck xảy ra khi n lớn (long document, high-res image patches)
- Giải pháp thực tế: truncation/chunking, sliding window, FlashAttention (IO-efficient, không giảm complexity nhưng giảm memory/latency), sparse attention, linear attention, RAG để giảm n đầu vào, hierarchical/chunked processing
- Ước lượng: n=8000 vs n=800 → ma trận attention gấp ~100 lần (với cùng d)

**Gợi ý trả lời:**
- **Công thức:** `scores = QKᵀ/√d_k` (n×n), `A = softmax(scores)`, `out = A·V`
- **Phức tạp:** thời gian O(n²·d), bộ nhớ O(n²) cho attention matrix (trừ khi dùng memory-efficient/flash)
- **Khi thành bottleneck:** n > vài nghìn (tài liệu dài, genomics, high-res patch), memory O(n²) vượt VRAM, latency budget chặt
- **Fix cho tình huống:** (1) long-doc → chunk 512–1024 token + aggregate; (2) sliding window attention; (3) FlashAttention để giảm memory/latency; (4) prefilter/retrieval để chỉ attend đoạn liên quan
- Đo bằng số: benchmark latency theo percentile (P50/P99) trên tập gồm doc dài, không chỉ trung bình

**Câu hỏi follow-up:**
1. FlashAttention có làm giảm độ phức tạp O(n²) không? Vậy nó giúp ích gì?
2. Với bài toán classification email dài 50k token, bạn thiết kế pipeline xử lý theo hướng nào?

**Dấu hiệu yếu:**
- Nói "attention là O(n²)" nhưng không gắn được với ma trận nào hoặc chiều nào (n vs d)
- Đề xuất "tăng GPU" mà không xử lý đặc điểm phân phối độ dài (5% doc dài là thủ phạm P99)

## Câu hỏi 8 — Positional encoding: vì sao transformer cần? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Transformer không có cấu trúc tuần tự như RNN, nên nó biết thứ tự từ bằng cách nào? So sánh sinusoidal positional encoding và learned positional embedding.

**Tình huống:** Bạn deploy model dịch thuật với max_seq_len = 512. Khi inference trên câu 600 token, model không báo lỗi mà trả kết quả mơ hồ (dịch sai trật tự từ ở nửa sau). Kiểm tra code phát hiện bạn không xử lý position embedding vượt quá 512. Bạn cần giải thích hiện tượng và phương án vá.

**Điểm nhà phỏng vấn mong đợi:**
- Attention permutation-invariant: không có PE thì "the cat sat" và "sat the cat" cho cùng representation
- Sinusoidal: PE(pos, 2i) = sin(pos/10000^{2i/d}), PE(pos, 2i+1) = cos(...) — hàm periodic, có thể extrapolate tương đối
- Learned: embedding table cho mỗi position — linh hoạt nhưng không extrapolate vượt max_len
- Các biến thể hiện đại: rotary embedding (RoPE), ALiBi — extrapolation tốt hơn cho dài hơn training length
- Xử lý vượt length: crop/stride/chunk, interpolate PE, hoặc dùng model hỗ trợ RoPE với scaling (NTK/YaRN — chỉ cần nhắc khái niệm chung)

**Gợi ý trả lời:**
- **Vai trò:** cộng (hoặc thêm vào embedding) để attention phân biệt vị trí; không có PE → mất trật tự ngữ pháp
- **Sinusoidal:** `PE_{(pos,2i)} = sin(pos / 10000^{2i/d})`, `PE_{(pos,2i+1)} = cos(pos / 10000^{2i/d})` — mỗi chiều có tần số khác nhau, encoding vị trí tương đối có thể học được
- **Learned:** `E[pos]` học từ data — tốt trong range train, hỏng khi vượt quá
- **Khi nào:** sinusoidal gốc (Vaswani) → learned (BERT/GPT-2) → RoPE (GPT-NeoX, LLaMA) vì hỗ trợ relative position + extrapolation
- **Fix tình huống:** giới hạn input ≤ 512 và báo lỗi rõ; hoặc chunk câu; hoặc dùng model với RoPE + phương pháp scaling context — không âm thầm truncate

**Câu hỏi follow-up:**
1. RoPE khác learned PE ở điểm nào khiến nó phổ biến trong LLM?
2. Nếu model train max 512 mà bắt buộc xử lý 2048 token, bạn đánh giá rủi ro "liều tăng context" ra sao?

**Dấu hiệu yếu:**
- Nói "PE cho model biết vị trí từ" mà không nêu được cơ chế (cộng vector / rotation) hay tính chất permutation-invariant của attention
- Không nhận ra lỗi âm thầm vượt max_len là bug sản phẩm nghiêm trọng (kết quả sai mà không báo lỗi)

## Câu hỏi 9 — Tình huống: loss NaN và gradient nổ khi huấn luyện LLM nhỏ (đánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn đang huấn luyện model transformer 120M tham số từ đầu với data 5 tỷ token. Sau 3.000 step, train loss đột ngột từ 3.1 → NaN. Log cho thấy: lr = 3e-4, warmup 2.000 step, bf16, gradient clipping 1.0, AdamW. Bạn điều tra ra sao?

**Tình huống (chi tiết):** Kiểm tra thêm: (1) sau step 2.800 có batch chứa sequence 1.024 token với 40% là token padding không bị mask trong loss; (2) max gradient norm trước clip là 2.4 → 180 ở step 2.999; (3) embedding weight có 3 element = inf sau step 3.000; (4) reproducing với seed cố định thì NaN xảy ra ở step 3.001 ± 5.

**Điểm nhà phỏng vấn mong đợi:**
- Hệ thống hóa chẩn đoán: log gradient norm theo step/layer, tìm layer đầu tiên có NaN/inf, kiểm tra data pipeline
- Nhận ra chain lỗi: padding không mask → loss trên token pad sai → gradient sai → clipping không cứu nổi khi inf đã lan → weight inf → NaN
- Phân biệt nguyên nhân thường gặp: lr quá lớn, numerical overflow bf16/fp16 (cần loss scaling), data hỏng (inf/nan token), attention logits quá lớn, weight decay/lr schedule sai
- Biết bước follow-up: dùng fp32 cho master weights + gradient scaler nếu fp16, mask loss đúng `loss = (loss * mask).sum()/mask.sum()`, sanitize data, giảm lr peak, tăng warmup
- Trách nhiệm kỹ sư: reproduce được (seed) = tiến gần root cause; thêm guard assertion `torch.isfinite` để fail-fast

**Gợi ý trả lời:**
- **Chẩn đoán theo thứ tự:** (1) xác định step đầu tiên NaN; (2) trace layer nào NaN trước (hook activation/grad); (3) audit batch data ở step đó; (4) kiểm tra config (lr, dtype, mask)
- **Root cause trong tình huống:** padding không được mask → cross-entropy tính trên token pad → tín hiệu sai lớn → grad spike → embedding inf → NaN lan toàn model
- **Clipping 1.0 không cứu:** clipping xử lý gradient lớn hữu hạn; không xử lý được inf/NaN và không sửa được dữ liệu sai
- **Các fix:**
  - Loss mask đúng: `labels[pad] = -100` (ignore_index) hoặc mask nhân tử
  - Data sanitation: filter token inf, kiểm tra tokenizer output
  - Numerics: bf16 + fp32 master weight; nếu fp16 thì GradScaler
  - Guard: `assert torch.isfinite(params).all()` định kỳ; alert khi grad norm > ngưỡng
  - Nếu do lr: giảm peak lr, kéo dài warmup — nhưng đây là fix sau khi data đúng
- **Quy trình tổng quát:** reproduce → binary search step → isolate layer → isolate batch → fix root → regression test

**Câu hỏi follow-up:**
1. Nếu NaN xảy ra ngẫu nhiên mỗi vài nghìn step dù data sạch, bạn nghi ngờ nguyên nhân nào tiếp theo?
2. Loss scaling trong fp16 hoạt động thế nào? Vì sao bf16 không cần scaler như fp16?

**Dấu hiệu yếu:**
- Đề xuất ngay "giảm lr" không audit data — che symptom, bug padding vẫn còn
- Không phân biệt được inf/NaN (đã hỏng) với gradient lớn (còn clip được)
- Không đề cập reproducibility bằng seed hoặc fail-fast assertion

## Câu hỏi 10 — Khi nào deep learning thất bại so với ML cổ điển? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Có dataset nào bạn sẽ chọn gradient boosting / linear model thay vì deep learning? Tiêu chí quyết định?

**Tình huống:** Startup của bạn có dataset 12.000 dòng, 45 feature tabular (income, age, region, lịch sử giao dịch...), nhãn là churn trong 3 tháng. Team ML đề xuất fine-tune một transformer trên tabular; bạn phải thuyết phục chọn XGBoost. Benchmark nội bộ: XGBoost AUC 0.87, MLP nhỏ AUC 0.84, transformer tabular AUC 0.855 — training time gấp 20 lần, inference gấp 8 lần, và XGBoost giải thích được bằng SHAP.

**Điểm nhà phỏng vấn mong đợi:**
- Nêu rõ tiêu chí: kích thước dữ liệu, cấu trúc dữ liệu (tabular vs hình ảnh/text/âm thanh), nhu cầu giải thích, latency/chi phí huấn luyện, độ ổn định khi dữ liệu lệch (drift)
- Deep learning thắng khi: dữ liệu lớn, cấu trúc (vision, audio, text, sequence), representation học tự động
- GBDT thắng khi: tabular nhỏ-vừa, feature engineering sẵn, cần interpretability, training nhanh, baseline mạnh
- Không "DL always": MLP trên tabular thường không vượt GBDT ở cỡ dữ liệu vừa; transformer tabular (như FT-Transformer) cần data lớn hơn để phát huy
- Thực hành: luôn chạy baseline GBDT trước; chỉ nâng cấp khi có bằng chứng cải thiện đủ bù chi phí

**Gợi ý trả lời:**
- **Chọn GBDT/linear khi:** n ≲ 100k–1M dòng, feature đã được đóng gói (one-hot/target encoding), yêu cầu giải thích/audit, retrain nhanh, đội nhỏ thiếu data pipeline DL
- **Chọn DL khi:** dữ liệu thô (ảnh, text, log, audio), n rất lớn, đa modal, benefit từ pretraining/transfer
- **Tiêu chí phỏng vấn:** (1) baseline mạnh, (2) delta chất lượng vs chi phí, (3) interpretability, (4) latency/chi phí inference, (5) maintainability
- **Trong tình huống:** XGBoost thắng cả AUC, training time, latency, interpretability → chọn XGBoost; transformer chỉ hợp lý nếu sau này có thêm text/log dữ liệu thô hoặc dataset lớn hơn nhiều
- Công thức nhắc đến: AUC và chi phí — so sánh `ΔAUC / (Δtraining_time + Δinfra_cost)`

**Câu hỏi follow-up:**
1. Sau 6 tháng, dataset tăng lên 5 triệu dòng và có thêm free-text notes. Bạn có đổi quyết định không? Tiêu chí nào thay đổi?
2. Làm sao thuyết phục stakeholder đã "mua" ý tưởng DL rằng GBDT tốt hơn, khi kết quả AUC chỉ hơn 0.015?

**Dấu hiệu yếu:**
- "DL mạnh hơn nên dùng DL" — không cân nhắc data size, interpretability, chi phí
- Không biết benchmark baseline GBDT trước khi xây pipeline phức tạp

## Câu hỏi 11 — Batch size, gradient accumulation và effective batch (đánh giá độ khó: 3 sao)

**Câu hỏi:** Giải thích effective batch size và gradient accumulation. Liệu tăng batch size từ 32 lên 4096 có luôn nhanh hơn và tốt hơn?

**Tình huống:** GPU của bạn chỉ chứa vừa batch 8 cho model vision 300M tham số. Bạn cần huấn luyện tương đương batch 256 như paper. Bạn dùng gradient accumulation. Tuy nhiên sau 2 tuần, accuracy cuối cùng thấp hơn paper 1.8% dù lr và schedule "theo đúng paper". Sếp yêu cầu bạn giải thích chênh lệch.

**Điểm nhà phỏng vấn mong đợi:**
- Effective batch = micro_batch × accumulation_steps × num_GPUs; tích lũy gradient trước optimizer step
- Không phải tương đương hoàn toàn: BN thống kê theo micro-batch; optimizer state update ít hơn; wall-clock time khác
- Large-batch training: cần điều chỉnh lr (linear scaling rule), warmup dài hơn; có ngưỡng "critical batch size" — vượt quá thì giảm marginal return
- Nguyên nhân chênh lệch trong tình huống: (a) BN với micro-batch 8 khác BN batch 256; (b) lr không scale đúng; (c) số optimizer step thực tế thay đổi → schedule/warmup lệch; (d) augmentation/dataloader khác
- Trả lời được vì sao "cùng paper config" vẫn ra kết quả khác

**Gợi ý trả lời:**
- **Gradient accumulation:** backward nhiều micro-batch, chia loss / accumulation_steps, chỉ `optimizer.step()` khi đủ N → mô phỏng batch lớn với VRAM nhỏ
- **Tương đương với batch 256 nếu:** loss được normalize đúng, không BN (hoặc BN dùng frozen/ghost BN), cùng số optimizer update và cùng lr schedule tính theo optimizer step
- **Khác biệt thật:**
  - BatchNorm: thống kê batch=8 ≠ batch=256 → đổi GroupNorm/LayerNorm hoặc freeze BN
  - Số update: accumulation 32 bước với micro 8 = 1 update cho 256 sample; paper với batch 256 cùng 100k sample → cùng số update, nhưng LR schedule theo step vs theo epoch phải khớp
  - Wall-clock: accumulation làm tăng backward nhưng giảm optimizer step → không phải "nhanh gấp 32 lần"
- **Large-batch:** lr tăng ~linear với batch (một số trường hợp cần sqrt scaling), warmup tăng; vượt critical batch size thì không cải thiện thêm, thậm chí generalize kém hơn
- **Cách verify:** log cả `global_step` (optimizer) và `samples_seen`; plot accuracy theo samples_seen để so apples-to-apples với paper

**Câu hỏi follow-up:**
1. Làm sao ước lượng critical batch size cho bài toán của bạn? Đo bằng gì?
2. Với accumulation, bạn log loss theo micro-batch hay theo optimizer step để so với paper? Vì sao curve có thể lệch?

**Dấu hiệu yếu:**
- Tưởng accumulation ≈ tăng VRAM rồi "y hệt" batch lớn, bỏ qua BN và số optimizer step
- Chỉ nói "chia loss cho accumulation_steps" mà không bàn đến lr schedule theo step/epoch

## Câu hỏi 12 — So sánh RNN/LSTM với transformer: còn dùng không? (đánh giá độ khó: 3 sao)

**Câu hỏi:** Transformer thay thế LSTM ở đâu và chưa thay thế hoàn toàn ở đâu? Với bài toán stream dữ liệu thời gian thực bạn chọn gì?

**Tình huống:** Hệ thống anomaly detection cho dòng metric server của bạn: mỗi phút 1.440 điểm, cần phát hiện bất thường trong cửa sổ 5 phút, latency quyết định < 100ms, dữ liệu đến liên tục (stream). Team đề xuất transformer với window 1440; bạn phát hiện peak VRAM 12GB và latency 350ms. Một đề xuất khác: LSTM + sliding window 60 điểm, latency 40ms, F1 = 0.88 vs transformer 0.91.

**Điểm nhà phỏng vấn mong đợi:**
- Transformer: parallel training, attention global, dài hạn dependency tốt, nhưng inference cho stream thường phải chạy lại toàn bộ cửa sổ n token với chi phí vẫn O(n²·d) thời gian và O(n²) bộ nhớ — causal mask chỉ chặn nhìn về tương lai, không giảm số cặp QK (chỉ khi decode từng token với KV cache mới tốn O(n·d) cho mỗi token mới, không phải O(n) cho cả window) → latency/VRAM
- RNN/LSTM: O(n) state cố định, rất phù hợp streaming/stateful inference, nhưng khó train song song, dependency dài hạn kém hơn
- Trade-off số liệu: F1 0.91 vs 0.88 (delta 0.03) đổi lấy latency 350ms vs 40ms và VRAM 12GB vs nhỏ — quyết định theo SLA
- Các lựa chọn trung gian: TCN, linear attention, state-space models (Mamba-khái niệm), online algorithms (EWMA, CUSUM) làm baseline
- Nhận thức được: không phải lúc nào SOTA benchmark thắng trong production

**Gợi ý trả lời:**
- **Transformer thắng:** batch offline, dữ liệu dài, có pretrain, cần representation mạnh; window cố định, có thể chấp nhận latency
- **LSTM/RNN thắng:** stream liên tục, stateful decode từng điểm, latency chặt, memory theo O(1) state, dữ liệu ít hơn
- **Phân tích tình huống:** SLA < 100ms loại transformer window 1440 (350ms); F1 0.88 đủ nếu business threshold cho phép; giải thích được delta 0.03 bằng cách thử hybrid: transformer offline tuning + LSTM online serving, hoặc distill transformer sang student nhỏ
- **Nêu được:** kiểm tra P99 latency không phải trung bình; đo VRAM peak khi inference batch=1
- **Baseline:** luôn so với EWMA/CUSUM/stats — với anomaly detection, rule-based thường đã mạnh

**Câu hỏi follow-up:**
1. Nếu F1 của LSTM chỉ 0.72 (cách quá xa), bạn xử lý mâu thuẫn SLA vs chất lượng ra sao? Đưa ra plan cụ thể.
2. State-space model (như Mamba) hứa hẹn O(n) và phù hợp stream — bạn sẽ đánh giá nó thế nào trước khi đưa vào production?

**Dấu hiệu yếu:**
- Chọn theo "transformer là tương lai" mà bỏ qua SLA 100ms và số đo latency thực tế
- So sánh F1 mà không so P99 latency/VRAM/chi phí; không đề xuất baseline đơn giản

---
*Bộ câu hỏi này bao phủ: optimizer & lr schedule (Câu 1–2), gradient & normalization (Câu 3–5), initialization (Câu 6), transformer/attention/PE (Câu 7–8), debug training thực tế (Câu 9), chọn phương pháp khi DL thất bại (Câu 10), batch/accumulation (Câu 11), và trade-off kiến trúc cho production (Câu 12). Mỗi tình huống nên được trả lời theo cấu trúc: chẩn đoán → nguyên nhân gốc → phương án vá → cách verify.*
