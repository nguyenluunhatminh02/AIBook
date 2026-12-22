"""Generate typing_28_1.ipynb — typing notebook for Lesson 28.1."""
import json

cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    })


md("""# Gõ lại tay — Lesson 28_1: Model Compression & Quantization

**Mục tiêu:** gõ lại từng dòng code BẰNG TAY (không copy-paste) để tạo muscle memory và hiểu ý nghĩa từng dòng.

**Quy tắc:**
1. Đọc ô markdown "Ý nghĩa" trước — giải thích từng dòng code.
2. Gõ code vào ô trống ngay bên dưới, nhấn Shift+Enter để chạy.
3. So sánh output thật với "Kết quả mong đợi" — khớp thì sang bước tiếp theo.
4. Nếu lệch: DỪNG lại, đọc lại "Ý nghĩa", tìm nguyên nhân (sai chính tả, sai indent, thiếu dấu phẩy...).
5. Chạy xong hết: Restart & Run All một lần cuối để kiểm tra toàn bộ.

**Lưu ý:** mở notebook từ thư mục `chapter28_1` (working directory = thư mục chứa file) để đường dẫn `verified_numbers.json` đúng. Toàn bộ số liệu trong bài đã được xác minh bằng `compute_numbers.py` (PRECOMPUTED FROM PYTHON).""")

md("""# Bước 1 — Import thư viện

```python
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
```

**Ý nghĩa:**
- `import json`: đọc file `verified_numbers.json` ở bước cuối để cross-check số liệu.
- `import time`: `time.perf_counter()` đo latency inference (Bước 17) — đồng hồ có độ phân giải cao hơn `time.time()`.
- `import numpy as np`: thao tác mảng, làm tròn (`np.round`), và `np.max(np.abs(w))` khi lượng tử hóa.
- `import torch` / `import torch.nn as nn`: PyTorch — mô hình, `nn.Linear`, `nn.ReLU`, `nn.CrossEntropyLoss`.
- `import torch.nn.utils.prune as prune`: module pruning chính thức của PyTorch (`l1_unstructured`, `ln_structured`, `remove`).
- `from sklearn.datasets import load_digits`: bộ digits 8x8 — 1797 mẫu, 64 feature, 10 lớp.
- `from sklearn.metrics import accuracy_score`: tỷ lệ dự đoán đúng trên tập test.
- `from sklearn.model_selection import train_test_split`: chia train/test có seed và stratify.

**Kết quả mong đợi:** không output — import chạy im lặng.""")
code("# ← gõ code Bước 1 vào đây")

md("""# Bước 2 — Tải dữ liệu và chia train/test

```python
np.random.seed(42)
torch.manual_seed(42)

digits = load_digits()
X = digits.data.astype(np.float32)
y = digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y,
)

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test)

print("train:", X_train.shape, "| test:", X_test.shape, "| classes:", len(np.unique(y)))
```

**Ý nghĩa:**
- `np.random.seed(42)` / `torch.manual_seed(42)`: cố định seed cho CẢ HAI thư viện — mọi số liệu trong bài chỉ đúng khi seed trùng.
- `digits.data.astype(np.float32)`: pixel 0–16 ép về float32 — dtype mà `nn.Linear` kỳ vọng (không ép sẽ thành float64 và lỗi dtype).
- `test_size=0.25`: 25% làm test → 450 mẫu; train 1347 mẫu.
- `stratify=y`: giữ tỷ lệ 10 lớp cân bằng ở cả train lẫn test — bỏ dòng này thì split lệch lớp, accuracy không tin được.
- `torch.tensor(X_train)`: chuyển mảng NumPy sang tensor (mặc định float32 theo dtype nguồn).
- `dtype=torch.long`: nhãn phải là long (int64) cho `CrossEntropyLoss` — sai dtype sẽ ném lỗi.
- `X_test_t` KHÔNG tạo `y_test_t` vì chỉ cần nhãn NumPy cho `accuracy_score`.

**Kết quả mong đợi:**
```
train: (1347, 64) | test: (450, 64) | classes: 10
```""")
code("# ← gõ code Bước 2 vào đây")

md("""# Bước 3 — Định nghĩa mô hình baseline MLP

```python
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = SimpleMLP()
```

**Ý nghĩa:**
- `class SimpleMLP(nn.Module)`: kế thừa `nn.Module` — bắt buộc để dùng `nn.Linear` làm submodule và `state_dict()`.
- `super().__init__()`: gọi constructor của `nn.Module` — BẮT BUỘC trước khi gán submodule, nếu không `nn.Linear` sẽ không được đăng ký (tham số "biến mất" khỏi `model.parameters()`).
- `self.fc1 = nn.Linear(64, 256)`: tầng đầy đủ 64 → 256; weight (256, 64) + bias (256,) = 16640 tham số.
- `self.fc2 = nn.Linear(256, 128)`: 256 → 128; 32896 tham số.
- `self.fc3 = nn.Linear(128, 10)`: 128 → 10 (10 lớp digits); 1290 tham số.
- `self.relu = nn.ReLU()`: hàm kích hoạt phi tuyến — không có nó thì 3 tầng tuyến tính gộp thành 1 tầng tuyến tính.
- `forward(self, x)`: định nghĩa luồng dữ liệu — PyTorch tự gọi khi bạn viết `model(x)`.
- `model = SimpleMLP()`: khởi tạo — mỗi `Linear` tự random weight (dùng RNG torch, nên seed ở Bước 2 quyết định kết quả).

**Kết quả mong đợi:** không output — định nghĩa class + khởi tạo chạy im lặng.""")
code("# ← gõ code Bước 3 vào đây")

md("""# Bước 4 — Huấn luyện baseline 50 epoch

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

model.train()
for epoch in range(50):
    optimizer.zero_grad()
    loss = criterion(model(X_train_t), y_train_t)
    loss.backward()
    optimizer.step()

print("training done — 50 epochs")
```

**Ý nghĩa:**
- `model.parameters()`: trả về generator mọi tham số đã đăng ký (weight + bias của 3 tầng) — truyền cho optimizer để cập nhật.
- `lr=0.001`: learning rate mặc định Adam — quá lớn sẽ phân kỳ, quá nhỏ hội tụ chậm.
- `model.train()`: chế độ train (quan trọng khi có Dropout/BatchNorm; ở mô hình này về mặt tương đương mặc định).
- `optimizer.zero_grad()`: XÓA gradient của iteration trước — PyTorch tích lũy gradient, không xóa sẽ cộng dồn sai.
- `loss = criterion(...)`: CrossEntropyLoss = softmax + negative log likelihood — chuẩn cho phân loại nhiều lớp.
- `loss.backward()`: lan truyền ngược, điền `grad` cho mọi tham số.
- `optimizer.step()`: Adam cập nhật trọng số theo gradient vừa tính.
- Vòng lặp 50 epoch = 50 lần duyệt toàn bộ 1347 mẫu train.

**Kết quả mong đợi:**
```
training done — 50 epochs
```""")
code("# ← gõ code Bước 4 vào đây")

md("""# Bước 5 — Đánh giá baseline: tham số, kích thước, accuracy

```python
model.eval()
with torch.no_grad():
    baseline_acc = accuracy_score(y_test, model(X_test_t).argmax(dim=1).numpy())

total_params = sum(p.numel() for p in model.parameters())
fp32_bytes = total_params * 4

print(f"params: {total_params:,} | size: {fp32_bytes/1024:.1f} KB | acc: {baseline_acc:.4f}")
```

**Ý nghĩa:**
- `model.eval()`: chế độ đánh giá — tắt các hành vi chỉ dùng khi train (Dropout, BatchNorm update).
- `with torch.no_grad()`: tắt tính toán gradient — tiết kiệm bộ nhớ và tăng tốc khi chỉ inference.
- `.argmax(dim=1)`: từ logits (450, 10) chọn chỉ số lớp có xác suất cao nhất → vector (450,).
- `.numpy()`: tensor → mảng NumPy để `accuracy_score` của sklearn chấp nhận được.
- `p.numel()`: số phần tử của mỗi tensor tham số; `sum(...)` = tổng 50.826 tham số.
- `total_params * 4`: FP32 = 4 byte/tham số → 203.304 byte = 198,5 KB.
- `:,` trong f-string: định dạng phân cách nghìn (50,826).

**Kết quả mong đợi:**
```
params: 50,826 | size: 198.5 KB | acc: 0.9844
```""")
code("# ← gõ code Bước 5 vào đây")

md("""# Bước 6 — Hàm lượng tử hóa symmetric per-tensor

```python
def quantize_symmetric(w, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(w)) / qmax
    w_q = np.round(w / scale).clip(-qmax, qmax)
    return w_q, scale
```

**Ý nghĩa:**
- `qmax = 2**(bits-1) - 1`: INT8 → 127, INT4 → 7 — giá trị dương lớn nhất của số nguyên có dấu.
- `scale = np.max(np.abs(w)) / qmax`: scale đối xứng — đưa khoảng weight [−max, +max] về [−qmax, +qmax]. Đây là "per-tensor" (một scale cho toàn tensor) và "symmetric" (âm/dương cùng scale).
- `np.round(w / scale)`: làm tròn về số nguyên — ĐÂY LÀ NƠI MẤT THÔNG TIN (quantization error); round là phép không khả vi, gradient không truyền qua được (quan trọng cho QAT ở Bước 10).
- `.clip(-qmax, qmax)`: chặn về khoảng hợp lệ của kiểu bits (phòng giá trị tròn vượt biên).
- Trả về `w_q` (số nguyên) và `scale` — lưu cả hai thì mới "dequantize" ngược lại được.

**Kết quả mong đợi:** không output — định nghĩa hàm chạy im lặng.""")
code("# ← gõ code Bước 6 vào đây")

md("""# Bước 7 — Áp dụng PTQ INT8 và đánh giá

```python
quant_int8 = SimpleMLP()
quant_int8.load_state_dict(model.state_dict())
int8_bytes = 0

for name, param in quant_int8.named_parameters():
    if "weight" in name:
        w_q, scale = quantize_symmetric(param.data.numpy(), 8)
        param.data = torch.tensor((w_q * scale).astype(np.float32))
        int8_bytes += param.numel() * 1
    else:
        int8_bytes += param.numel() * 4

quant_int8.eval()
with torch.no_grad():
    int8_acc = accuracy_score(y_test, quant_int8(X_test_t).argmax(dim=1).numpy())

print(f"INT8: {int8_bytes/1024:.1f} KB | {fp32_bytes/int8_bytes:.2f}x | acc: {int8_acc:.4f}")
```

**Ý nghĩa:**
- `quant_int8 = SimpleMLP()` + `load_state_dict(...)`: tạo mô hình TRỐNG rồi sao chép toàn bộ trọng số baseline — mô hình gốc `model` không bị đụng tới.
- `named_parameters()`: duyệt (tên, tensor) — tên chứa `"weight"` thì lượng tử hóa, chứa `"bias"` thì giữ nguyên FP32 (bias nhỏ, để FP32 cho an toàn).
- `quantize_symmetric(..., 8)`: INT8 — mỗi weight còn 1 byte thay vì 4 byte.
- `param.data = torch.tensor((w_q * scale).astype(np.float32))`: dequantize ngay (nhân lại scale) để inference chạy FP32 — đây là MÔ PHỎNG: weight thực tế đã làm tròn vào lưới INT8, nhưng ta vẫn tính bằng float. TensorRT/oneDNN thật sẽ tính bằng kernel INT8.
- `int8_bytes += param.numel() * 1` / `* 4`: weight tính 1 byte (INT8), bias tính 4 byte (FP32).
- `fp32_bytes/int8_bytes`: tỷ lệ nén — 198,5 KB / 50,8 KB ≈ 3,91 lần (gần đúng 4× vì bias chưa nén).

**Kết quả mong đợi:**
```
INT8: 50.8 KB | 3.91x | acc: 0.9844
```
Accuracy KHÔNG giảm — digits là bài dễ, weight phân bố đều nên lưới 256 mức INT8 đủ để giữ nguyên dự đoán.""")
code("# ← gõ code Bước 7 vào đây")

md("""# Bước 8 — Áp dụng PTQ INT4 và đánh giá

```python
quant_int4 = SimpleMLP()
quant_int4.load_state_dict(model.state_dict())
int4_bytes = 0

for name, param in quant_int4.named_parameters():
    if "weight" in name:
        w_q, scale = quantize_symmetric(param.data.numpy(), 4)
        param.data = torch.tensor((w_q * scale).astype(np.float32))
        int4_bytes += int(np.ceil(param.numel() * 0.5))
    else:
        int4_bytes += param.numel() * 4

quant_int4.eval()
with torch.no_grad():
    int4_acc = accuracy_score(y_test, quant_int4(X_test_t).argmax(dim=1).numpy())

print(f"INT4: {int4_bytes/1024:.1f} KB | {fp32_bytes/int4_bytes:.2f}x | acc: {int4_acc:.4f}")
```

**Ý nghĩa:**
- `quantize_symmetric(..., 4)`: INT4 — chỉ 16 mức (−8..7) thay vì 256 mức của INT8 → error lớn hơn hẳn.
- `int(np.ceil(param.numel() * 0.5))`: INT4 = 0,5 byte/tham số; `np.ceil` làm tròn LÊN vì không có nửa byte nào trong file — 50.432 weight × 0,5 = 25.216 byte.
- `* 4` cho bias: bias vẫn FP32 như INT8.
- So sánh với Bước 7: INT4 nén ~7,6 lần so với FP32 (gần gấp đôi INT8) — đổi lấy error lượng tử lớn hơn.

**Kết quả mong đợi:**
```
INT4: 26.2 KB | 7.59x | acc: 0.9844
```
Vẫn 0.9844 — với mô hình nhỏ này INT4 weight-only vẫn đủ chính xác. Thực tế mô hình lớn hơn (LLM) thường mất 1–5% accuracy ở INT4 weight-only.""")
code("# ← gõ code Bước 8 vào đây")

md("""# Bước 9 — PTQ INT4 có cả activation (calibration one-shot)

```python
Q4 = 7

def fq_fixed(t, scale):
    return torch.round(t / scale).clamp(-Q4 - 1, Q4) * scale if scale > 0 else t

def calibrate_scales(m, sample):
    scales = {}
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "weight" in n:
                scales[n] = (p.abs().max() / Q4).item()
        scales["in0"] = (sample.abs().max() / Q4).item()
        h = torch.relu(m.fc1(sample))
        scales["h1"] = (h.abs().max() / Q4).item()
        h = torch.relu(m.fc2(h))
        scales["h2"] = (h.abs().max() / Q4).item()
    return scales

def eval_ptq_fixed(m, scales):
    orig = {n: p.data.clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "weight" in n:
                p.data = fq_fixed(p.data, scales[n])
        x = fq_fixed(X_test_t, scales["in0"])
        h = fq_fixed(torch.relu(m.fc1(x)), scales["h1"])
        h = fq_fixed(torch.relu(m.fc2(h)), scales["h2"])
        out = m.fc3(h)
        acc = accuracy_score(y_test, out.argmax(1).numpy())
    for n, p in m.named_parameters():
        p.data = orig[n]
    return acc

scales = calibrate_scales(model, X_train_t)
ptq4_act_acc = eval_ptq_fixed(model, scales)
print(f"PTQ INT4 (weights + activations): {ptq4_act_acc:.4f}")
```

**Ý nghĩa:**
- `Q4 = 7`: hằng số INT4 dùng cho cả weight lẫn activation.
- `fq_fixed(t, scale)`: fake-quant một tensor — làm tròn vào lưới INT4 rồi nhân lại scale (mô phỏng tính toán INT4 trong khung FP32).
- `calibrate_scales(m, sample)`: calibration = CHỈ XEM 1 batch train để ước lượng scale; `sample.abs().max()` là one-shot max calibration (đơn giản nhất, cũng là mặc định của nhiều framework).
- `"in0"/"h1"/"h2"`: scale cho input và hai hidden layer — activation đổi sau mỗi tầng nên cần scale riêng từng tầng (khác weight có scale cố định).
- `orig = {n: p.data.clone()}`: LƯU lại weight gốc trước khi lượng tử hóa — `clone()` tạo bản sao, nếu không clone thì `p.data = ...` sẽ ghi đè và mất weight baseline.
- Sửa `p.data` rồi eval rồi `p.data = orig[n]`: mô phỏng PTQ trên cùng mô hình mà không làm hỏng `model` cho các bước sau.
- Điểm mấu chốt: Bước 7/8 chỉ lượng tử weight (output gần như nguyên), còn bước này cả ACTIVATION cũng làm tròn → error cộng dồn qua 3 tầng → accuracy giảm.

**Kết quả mong đợi:**
```
PTQ INT4 (weights + activations): 0.9756
```
Giảm 0.0089 so với baseline 0.9844 — activation quantization là "hung thủ" chính, không phải weight.""")
code("# ← gõ code Bước 9 vào đây")

md("""# Bước 10 — QAT: huấn luyện với fake-quant (STE)

```python
def qat_int4(m, epochs=50, lr=0.0005):
    qm = SimpleMLP()
    qm.load_state_dict(m.state_dict())
    sc = calibrate_scales(m, X_train_t)
    opt = torch.optim.Adam(qm.parameters(), lr=lr)
    qm.train()
    for _ in range(epochs):
        saved = {}
        with torch.no_grad():
            for n, p in qm.named_parameters():
                if "weight" in n:
                    saved[n] = p.data.clone()
                    p.data = fq_fixed(p.data, sc[n])
        opt.zero_grad()
        x = fq_fixed(X_train_t, sc["in0"])
        h = fq_fixed(torch.relu(qm.fc1(x)), sc["h1"])
        h = fq_fixed(torch.relu(qm.fc2(h)), sc["h2"])
        out = qm.fc3(h)
        loss = criterion(out, y_train_t)
        loss.backward()
        with torch.no_grad():
            for n, p in qm.named_parameters():
                if n in saved:
                    p.data = saved[n]
        opt.step()
    qm.eval()
    with torch.no_grad():
        for n, p in qm.named_parameters():
            if "weight" in n:
                p.data = fq_fixed(p.data, sc[n])
        x = fq_fixed(X_test_t, sc["in0"])
        h = fq_fixed(torch.relu(qm.fc1(x)), sc["h1"])
        h = fq_fixed(torch.relu(qm.fc2(h)), sc["h2"])
        out = qm.fc3(h)
        return accuracy_score(y_test, out.argmax(1).numpy())

qat4_acc = qat_int4(model, epochs=50)
print(f"QAT INT4: {qat4_acc:.4f} | PTQ: {ptq4_act_acc:.4f} | baseline: {baseline_acc:.4f}")
```

**Ý nghĩa:**
- QAT (Quantization-Aware Training): thay vì lượng tử hóa SAU khi train (PTQ), ta cho mô hình "cảm nhận" quantization error NGAY TRONG lúc train.
- `qm = SimpleMLP()` + `load_state_dict`: bắt đầu từ weight baseline đã train — không train lại từ đầu.
- `sc = calibrate_scales(m, X_train_t)`: scale FROZEN (đóng băng) — không cập nhật trong QAT để mạng không "chạy theo" scale biến đổi.
- `saved[n] = p.data.clone()`: backup weight FP32 trước khi fake-quant.
- `p.data = fq_fixed(p.data, sc[n])`: thay weight bằng bản làm tròn INT4 trước khi forward — mô hình thấy sai số lượng tử trong forward.
- Forward thủ công tầng `fc1 → relu → fq → fc2 → ...`: chèn `fq_fixed` vào sau mỗi tầng (forward mặc định của `nn.Linear` không có chỗ chèn này).
- `loss.backward()`: gradient đi qua `torch.round` — đây là STE (Straight-Through Estimator): round không khả vi nhưng ta "giả vờ" gradient = 1, gradient vẫn chảy về weight FP32.
- `p.data = saved[n]` SAU backward nhưng TRƯỚC `opt.step()`: khôi phục weight FP32 để optimizer cập nhật trên giá trị thật (nếu cập nhật trên giá trị đã làm tròn, weight sẽ kẹt trên lưới lượng tử và không học được).
- `lr=0.0005` (nhỏ hơn baseline 0.001): QAT nhạy hơn, LR lớn làm weight nhảy khỏi lưới lượng tử liên tục.
- Sau 50 epoch: eval lần cuối với weight đã làm tròn — kết quả phản ánh mô hình thật sẽ deploy.

**Kết quả mong đợi:**
```
QAT INT4: 0.9800 | PTQ: 0.9756 | baseline: 0.9844
```
QAT thu hồi +0.0044 (đúng một nửa) độ hỏng của PTQ: 0.9756 → 0.9800. Còn thiếu 0.0044 so với baseline — QAT tiệm cận nhưng không hoàn nguyên tuyệt đối.""")
code("# ← gõ code Bước 10 vào đây")

md("""# Bước 11 — Helper pruning: fine-tune có mask, bake, sparsity

```python
def finetune_with_masks(pruned_model, epochs=20, lr=0.001):
    opt = torch.optim.Adam(pruned_model.parameters(), lr=lr)
    pruned_model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = criterion(pruned_model(X_train_t), y_train_t)
        loss.backward()
        opt.step()
    pruned_model.eval()

def bake_masks(pruned_model):
    for module in pruned_model.modules():
        if hasattr(module, "weight_mask"):
            prune.remove(module, "weight")

def sparsity_of(m):
    nz = sum((p.abs() > 1e-6).sum().item() for p in m.parameters())
    return 1.0 - nz / total_params, nz
```

**Ý nghĩa:**
- `finetune_with_masks`: huấn luyện lại sau khi prune. PyTorch prune dùng cơ chế reparameterization: gradient tới weight đã prune bằng 0 (vì forward nhân với mask) → weight zero giữ nguyên vĩnh viễn trong lúc fine-tune, KHÔNG cần mask lại thủ công.
- `criterion` / `X_train_t` / `y_train_t`: dùng lại biến toàn cục từ Bước 4 và Bước 2.
- `bake_masks`: sau fine-tune, `prune.remove` "nướng" mask vào tensor — `weight_orig × mask` thành giá trị zero THẬT trong `weight`, xóa bỏ cơ chế reparameterization. Đây là bước bắt buộc trước khi đo sparsity hoặc serialize model.
- `hasattr(module, "weight_mask")`: mask chỉ tồn tại khi module đã bị prune — module chưa prune sẽ bỏ qua.
- `sparsity_of`: `p.abs() > 1e-6` coi weight ≤ 1e-6 là zero (chống nhiễu số); trả về (tỷ lệ sparsity, số weight khác 0).
- `1.0 - nz / total_params`: sparsity = 1 − (khác 0 / tổng) — 0 = không có weight nào bị zero.

**Kết quả mong đợi:** không output — định nghĩa 3 hàm chạy im lặng.""")
code("# ← gõ code Bước 11 vào đây")

md("""# Bước 12 — Unstructured pruning 50% (L1 magnitude)

```python
pruned_unstr = SimpleMLP()
pruned_unstr.load_state_dict(model.state_dict())

for module in pruned_unstr.modules():
    if isinstance(module, nn.Linear):
        prune.l1_unstructured(module, name="weight", amount=0.5)

finetune_with_masks(pruned_unstr, epochs=20)
bake_masks(pruned_unstr)

sp_unstr, nz_unstr = sparsity_of(pruned_unstr)
with torch.no_grad():
    unstr_acc = accuracy_score(y_test, pruned_unstr(X_test_t).argmax(dim=1).numpy())

print(f"sparsity: {sp_unstr:.2%} | non-zero: {nz_unstr:,} | acc: {unstr_acc:.4f}")
```

**Ý nghĩa:**
- `pruned_unstr.modules()`: duyệt MỌI module con (3 tầng Linear) — không dùng `named_modules()` vì không cần tên.
- `isinstance(module, nn.Linear)`: chỉ prune tầng Linear — ReLU không có weight để prune.
- `prune.l1_unstructured(module, name="weight", amount=0.5)`: "unstructured" = prune từng weight ĐỘC LẬP (không theo hình dạng); "l1" = bỏ 50% weight có |w| NHỎ NHẤT (magnitude pruning). Weight to (quan trọng) được giữ.
- `amount=0.5`: đúng 50% số weight của mỗi tầng bị zero.
- Unstructured → sparsity rải rác hỗn độn: kernel GPU thường KHÔNG nhanh hơn (vẫn phải đọc đủ số), nên lợi ích chính là nén file dạng sparse.
- `finetune_with_masks(..., 20)`: 20 epoch huấn luyện lại — weight còn lại bù phần thông tin mất đi.
- `bake_masks` rồi mới `sparsity_of`: PHẢI bake trước, nếu không `weight_orig` vẫn giữ giá trị cũ và sparsity đo ra = 0.

**Kết quả mong đợi:**
```
sparsity: 49.61% | non-zero: 25,610 | acc: 0.9844
```
Sparsity ~50% (49.61% vì bias không prune: 394 bias + 25.216 weight sống = 25.610). Accuracy giữ nguyên 0.9844 — digits dư thừa tham số nên prune 50% không đau.""")
code("# ← gõ code Bước 12 vào đây")

md("""# Bước 13 — Structured pruning 20% neuron (L1 row-norm)

```python
pruned_struct = SimpleMLP()
pruned_struct.load_state_dict(model.state_dict())

for module in pruned_struct.modules():
    if isinstance(module, nn.Linear):
        prune.ln_structured(module, name="weight", amount=0.2, n=1, dim=0)

finetune_with_masks(pruned_struct, epochs=20)
bake_masks(pruned_struct)

sp_struct, nz_struct = sparsity_of(pruned_struct)
with torch.no_grad():
    struct_acc = accuracy_score(y_test, pruned_struct(X_test_t).argmax(dim=1).numpy())

print(f"sparsity: {sp_struct:.2%} | non-zero: {nz_struct:,} | acc: {struct_acc:.4f}")
```

**Ý nghĩa:**
- `ln_structured` vs `l1_unstructured`: "structured" = prune theo HÌNH DẠNG — ở đây `dim=0` cắt nguyên DÒNG của weight matrix = xóa hẳn một neuron (output unit).
- `n=1`: norm bậc 1 (tổng |w| của dòng) để chấm điểm neuron — dòng nào tổng |w| nhỏ nhất thì bị xóa.
- `amount=0.2`: 20% neuron mỗi tầng bị zero hóa (fc1: 51/256, fc2: 25/128, fc3: 2/10 dòng).
- Structured → weight matrix THẬT SỰ nhỏ lại sau khi remove cột/rơi tương ứng — kernel GPU nhanh hơn, file nhỏ hơn không cần sparse format.
- Đổi lại: xóa nguyên neuron là quyết định "cồng kềnh" hơn xóa weight lẻ tẻ → accuracy thường đau hơn (xem kết quả).
- `bake_masks` + `sparsity_of`: quy trình giống Bước 12.

**Kết quả mong đợi:**
```
sparsity: 20.02% | non-zero: 40,650 | acc: 0.8933
```
Accuracy giảm 0.0911 (0.9844 → 0.8933) dù sparsity chỉ 20% — structured pruning "mạnh tay hơn" per-unit sparsity. So sánh với Bước 12: cùng fine-tune 20 epoch, unstructured 50% không mất điểm, structured 20% mất 9 điểm.""")
code("# ← gõ code Bước 13 vào đây")

md("""# Bước 14 — Định nghĩa student model nhỏ

```python
class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

student = SmallMLP()
student_params = sum(p.numel() for p in student.parameters())
print("student params:", f"{student_params:,}")
```

**Ý nghĩa:**
- Student = mô hình NHỎ hơn teacher (baseline `model`): 2 tầng thay vì 3, hidden 64 thay vì 256/128.
- `nn.Linear(64, 64)` + `nn.Linear(64, 10)`: (4096+64) + (640+10) = 4.810 tham số — chỉ ~9,5% của teacher (50.826).
- `student = SmallMLP()`: khởi tạo — dùng RNG torch (thứ tự sau các mô hình ở Bước 7/8/10/12/13 nên seed 42 cho kết quả tái lập).
- Knowledge Distillation (Bước 15): student sẽ học TỪ teacher (soft labels) thay vì chỉ học từ nhãn cứng.

**Kết quả mong đợi:**
```
student params: 4,810
```""")
code("# ← gõ code Bước 14 vào đây")

md("""# Bước 15 — Knowledge Distillation: huấn luyện student

```python
teacher = model
T, alpha = 3.0, 0.7
opt_s = torch.optim.Adam(student.parameters(), lr=0.001)

student.train()
for epoch in range(50):
    opt_s.zero_grad()
    s_logits = student(X_train_t)
    with torch.no_grad():
        t_logits = teacher(X_train_t)
    soft_loss = nn.functional.kl_div(
        torch.log_softmax(s_logits / T, dim=1),
        torch.softmax(t_logits / T, dim=1),
        reduction="batchmean",
    ) * (T ** 2)
    hard_loss = criterion(s_logits, y_train_t)
    loss = alpha * soft_loss + (1 - alpha) * hard_loss
    loss.backward()
    opt_s.step()

print("distillation done — 50 epochs")
```

**Ý nghĩa:**
- `teacher = model`: teacher là mô hình baseline ĐÃ train (đóng băng — `with torch.no_grad()` chặn gradient, teacher không bị thay đổi).
- `T = 3.0` (temperature): chia logits trước khi softmax — T lớn làm phân phối "mềm" hơn, lộ ra thông tin thứ hạng (class nào rank 2, 3...) mà nhãn cứng không có. Đây là "dark knowledge" student học được.
- `torch.log_softmax(s_logits / T)`: log của softmax student đã temperature — dạng này ổn định số học hơn `log(softmax(x))` (tránh log(0)).
- `nn.functional.kl_div(log_q, p, reduction="batchmean")`: KL divergence D_KL(p ‖ q) — đo student "xa" teacher bao nhiêu theo phân phối mềm. `batchmean` chia theo batch size (chuẩn hóa đúng cho gradient).
- `* (T ** 2)`: hệ số bù — gradient của KL tăng O(1/T²) khi T lớn, nhân T² đưa gradient về cùng thang với T=1.
- `hard_loss = criterion(...)`: cross-entropy với nhãn thật — student vẫn cần đúng nhãn, không chỉ giống teacher.
- `alpha = 0.7`: 70% học từ teacher mềm, 30% từ nhãn cứng — `alpha` cao ưu tiên dark knowledge.
- `loss = alpha * soft + (1-alpha) * hard`: tổ hợp tuyến tính hai nguồn giám sát.
- Student học 50 epoch với cả hai loss — đây là cách "nén" teacher 10,57× vào student.

**Kết quả mong đợi:**
```
distillation done — 50 epochs
```""")
code("# ← gõ code Bước 15 vào đây")

md("""# Bước 16 — Đánh giá student và so sánh với teacher

```python
student.eval()
with torch.no_grad():
    student_acc = accuracy_score(y_test, student(X_test_t).argmax(dim=1).numpy())

student_size = student_params * 4
print(f"student: {student_params:,} params | {student_size/1024:.1f} KB | acc: {student_acc:.4f}")
print(f"compression: {total_params/student_params:.2f}x | retention: {student_acc/baseline_acc:.2%}")
```

**Ý nghĩa:**
- `student.eval()` + `no_grad()`: đánh giá student giống hệt cách đánh giá baseline ở Bước 5 — cùng tập test, cùng metric, so sánh công bằng.
- `student_size = student_params * 4`: student vẫn FP32 → 4.810 × 4 = 19.240 byte = 18,8 KB.
- `total_params/student_params`: 50.826 / 4.810 = 10,57 lần nén — student nhỏ hơn 10 lần TEACHER.
- `student_acc/baseline_acc`: tỷ lệ giữ lại accuracy — 0,9044/0,9844 ≈ 91,87%.
- So sánh các phương pháp: distillation vừa nhỏ (18,8 KB — nhỏ hơn cả INT4 PTQ 26,2 KB) vừa nhanh (xem Bước 17), nhưng mất ~8 điểm accuracy.

**Kết quả mong đợi:**
```
student: 4,810 params | 18.8 KB | acc: 0.9044
compression: 10.57x | retention: 91.87%
```""")
code("# ← gõ code Bước 16 vào đây")

md("""# Bước 17 — Benchmark latency inference

```python
def benchmark(m, n=200):
    m.eval()
    with torch.no_grad():
        for _ in range(10):
            m(X_test_t)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        with torch.no_grad():
            m(X_test_t)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))

lat_base = benchmark(model)
lat_int8 = benchmark(quant_int8)
lat_student = benchmark(student)

print(f"baseline: {lat_base:.3f} ms | INT8: {lat_int8:.3f} ms | student: {lat_student:.3f} ms")
```

**Ý nghĩa:**
- `benchmark(m, n=200)`: đo n lần, lấy TRUNG VỊ (median) — median robust hơn mean với outlier (lần đầu tiên JVM/BLAS warmup chậm).
- `for _ in range(10)`: WARMUP 10 lần trước khi đo — lần chạy đầu tiên chậm do cache/allocator chưa nóng, nếu không warmup thì median vẫn bị lệch.
- `time.perf_counter()`: đồng hồ monotonic cao độ phân giải — chênh lệch giữa 2 lệnh quanh `model(...)` là thời gian inference thật.
- `* 1000`: giây → mili giây.
- Batch = toàn bộ 450 mẫu test mỗi lần gọi — đây là throughput theo batch, không phải latency 1 mẫu.
- `quant_int8` (mô phỏng dequant FP32): kỳ vọng ~xấp xỉ baseline — PyTorch không có kernel INT8 thật ở đây, nên KHÔNG nhanh hơn. Kernel INT8 thật (TensorRT, oneDNN) mới cho speedup ~2–4×.
- `student`: ít tầng và nhỏ hơn hẳn → nhanh hơn baseline thực sự.

**Kết quả mong đợi (số cụ thể thay đổi theo máy — so sánh TƯƠNG ĐỐI):**
```
baseline: ~0.30 ms | INT8: ~0.30 ms | student: ~0.09 ms
```
Mối quan hệ cần thấy: INT8 ≈ baseline (mô phỏng không nhanh), student nhanh hơn baseline ~3–4× (tham số ít hơn 10,57×).""")
code("# ← gõ code Bước 17 vào đây")

md("""# Bước 18 — Bảng tổng hợp và cross-check verified_numbers.json

```python
print(f"{'method':<28} {'size KB':>8} {'acc':>8} {'compress':>9}")
print("-" * 57)
print(f"{'Baseline FP32':<28} {fp32_bytes/1024:>8.1f} {baseline_acc:>8.4f} {'1.00x':>9}")
print(f"{'PTQ INT8 (weights)':<28} {int8_bytes/1024:>8.1f} {int8_acc:>8.4f} {fp32_bytes/int8_bytes:>8.2f}x")
print(f"{'PTQ INT4 (weights)':<28} {int4_bytes/1024:>8.1f} {int4_acc:>8.4f} {fp32_bytes/int4_bytes:>8.2f}x")
print(f"{'PTQ INT4 (w+acts)':<28} {'-':>8} {ptq4_act_acc:>8.4f} {'-':>9}")
print(f"{'QAT INT4 (w+acts)':<28} {'-':>8} {qat4_acc:>8.4f} {'-':>9}")
print(f"{'Unstructured prune 50%':<28} {fp32_bytes/1024:>8.1f} {unstr_acc:>8.4f} {'sparse':>9}")
print(f"{'Structured prune 20%':<28} {fp32_bytes/1024:>8.1f} {struct_acc:>8.4f} {'sparse':>9}")
print(f"{'Knowledge distillation':<28} {student_size/1024:>8.1f} {student_acc:>8.4f} {total_params/student_params:>8.2f}x")

with open("verified_numbers.json", encoding="utf-8") as f:
    sol = json.load(f)

assert round(baseline_acc, 4) == sol["baseline"]["accuracy"]
assert round(int8_acc, 4) == sol["ptq_int8"]["accuracy"]
assert round(int4_acc, 4) == sol["ptq_int4"]["accuracy"]
assert round(ptq4_act_acc, 4) == sol["ptq_int4_acts"]["accuracy"]
assert round(qat4_acc, 4) == sol["qat_int4"]["accuracy"]
assert round(unstr_acc, 4) == sol["unstructured_pruning"]["accuracy"]
assert nz_unstr == sol["unstructured_pruning"]["non_zero"]
assert round(struct_acc, 4) == sol["structured_pruning"]["accuracy"]
assert nz_struct == sol["structured_pruning"]["non_zero"]
assert round(student_acc, 4) == sol["knowledge_distillation"]["student_accuracy"]
assert student_params == sol["knowledge_distillation"]["student_params"]
print("All numbers match verified_numbers.json exactly.")
```

**Ý nghĩa:**
- Bảng tổng hợp 8 dòng: mọi phương pháp compression của bài trên CÙNG một tập test — so sánh trực tiếp được size / accuracy / compression.
- `{'-':>8}`: cột size để `-` cho các phương pháp không đổi size lưu trữ theo cách đơn giản (PTQ w+acts và QAT chỉ mô phỏng trong lúc tính toán).
- `{'sparse':>9}`: pruning có sparsity thật nhưng size dense không đổi — cần sparse format mới nén file (ghi rõ thay vì phóng đại).
- `with open(...) as f`: mở file JSON — CHẠY NOTEBOOK TỪ THƯ MỤC `chapter28_1` nếu không sẽ FileNotFoundError.
- `round(x, 4)`: số trong JSON đã làm tròn 4 chữ số — so `==` tuyệt đối (không dùng epsilon).
- 11 assert: mỗi assert kiểm tra MỘT số liệu; nếu lệch ở đâu, `AssertionError` báo đúng dòng đó — bạn biết ngay bước nào reproduce sai (thường do chạy sai thứ tự hoặc thiếu seed).
- `nz_unstr == ...` so sánh số nguyên tuyệt đối (không round).

**Kết quả mong đợi:** bảng 8 dòng in ra, sau đó:
```
All numbers match verified_numbers.json exactly.
```
Nếu thấy `AssertionError`: đọc lại ô "Ý nghĩa" của bước tương ứng với số bị assert, kiểm tra seed/thứ tự chạy, rồi Restart & Run All.""")
code("# ← gõ code Bước 18 vào đây")

md("""## Checklist

- [ ] Đã gõ tay cả 18 bước, KHÔNG copy-paste dòng code nào.
- [ ] Mỗi ô chạy không lỗi (đặc biệt Bước 9/10 — chú ý indent và `with torch.no_grad()`).
- [ ] Bước 5 in đúng `params: 50,826 | size: 198.5 KB | acc: 0.9844`.
- [ ] Bước 7 in đúng `INT8: 50.8 KB | 3.91x | acc: 0.9844`.
- [ ] Bước 8 in đúng `INT4: 26.2 KB | 7.59x | acc: 0.9844`.
- [ ] Bước 9 in đúng `PTQ INT4 (weights + activations): 0.9756`.
- [ ] Bước 10 in đúng `QAT INT4: 0.9800 | PTQ: 0.9756 | baseline: 0.9844`.
- [ ] Bước 12 in đúng `sparsity: 49.61% | non-zero: 25,610 | acc: 0.9844`.
- [ ] Bước 13 in đúng `sparsity: 20.02% | non-zero: 40,650 | acc: 0.8933`.
- [ ] Bước 16 in đúng `student: 4,810 params | 18.8 KB | acc: 0.9044` và `retention: 91.87%`.
- [ ] Assert cross-check (Bước 18) pass, in `All numbers match...`.
- [ ] Giải thích được bằng lời: vì sao PTQ weight-only INT4 không mất điểm nhưng PTQ có activation mất 0.0089? Vì sao structured prune 20% đau hơn unstructured prune 50%?

**Nếu lệch ở bước nào:** đọc lại ô "Ý nghĩa" của bước đó, kiểm tra chính tả tên biến, indent, dấu phẩy/chấm phẩy — rồi chạy lại ô đó. Vẫn sai thì Restart & Run All để xem lỗi xuất hiện từ đầu. Số trong Bước 17 (latency) thay đổi theo máy — chỉ so sánh tương đối.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = "/home/kronosss2002/Desktop/AIBook/chapter28_1/typing_28_1.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

n_md = sum(1 for c in cells if c["cell_type"] == "markdown")
n_code = sum(1 for c in cells if c["cell_type"] == "code")
print(f"Wrote {out}")
print(f"markdown cells: {n_md}, code cells: {n_code}")
