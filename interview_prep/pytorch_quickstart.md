# PyTorch Quickstart cho TensorFlow Users

Hướng dẫn chuyển đổi từ TensorFlow/Keras sang PyTorch — tập trung vào các thao tác tương đương, training loop, data loading, model saving, GPU usage và distributed training cơ bản.

**Tham khảo AIBook:**
- Chapter 10: Keras & ANN (11 bài) — nền tảng neural network
- Chapter 11: Training Deep Neural Networks (9 bài) — optimization, regularization
- Chapter 12: Custom Models & TensorFlow (11 bài) — custom training loop
- Chapter 13: Loading & Preprocessing Data (13 bài) — data pipeline
- Chapter 19: Training & Deploying TensorFlow at Scale (23 bài) — distributed training

---

## 1. Tensor Operations — TensorFlow vs PyTorch

### 1.1 Tạo tensor

```python
# TensorFlow
import tensorflow as tf
x_tf = tf.constant([[1, 2], [3, 4]])
y_tf = tf.random.normal([3, 4])
z_tf = tf.zeros([2, 3])

# PyTorch
import torch
x_pt = torch.tensor([[1, 2], [3, 4]])
y_pt = torch.randn(3, 4)
z_pt = torch.zeros(2, 3)
```

### 1.2 Operations cơ bản

```python
# TensorFlow
tf.add(a, b)          # hoặc a + b
tf.matmul(a, b)       # hoặc a @ b
tf.reduce_mean(x)     # mean
tf.reduce_sum(x)      # sum
tf.reshape(x, [2, 3])

# PyTorch
torch.add(a, b)       # hoặc a + b
torch.matmul(a, b)    # hoặc a @ b
torch.mean(x)         # mean
torch.sum(x)          # sum
torch.reshape(x, (2, 3))
```

### 1.3 Gradient computation

```python
# TensorFlow — GradientTape
with tf.GradientTape() as tape:
    y = model(x)
    loss = tf.reduce_mean((y - y_true) ** 2)
grads = tape.gradient(loss, model.trainable_variables)

# PyTorch — autograd
y = model(x)
loss = torch.mean((y - y_true) ** 2)
loss.backward()  # tính gradient cho tất cả tensor có requires_grad=True
# grads nằm trong param.grad
```

**Khác biệt quan trọng:**
- TensorFlow dùng `GradientTape` — explicit context manager
- PyTorch dùng `autograd` — implicit, tự động track operations trên tensor có `requires_grad=True`
- PyTorch cần `optimizer.zero_grad()` trước mỗi backward (không tự động clear)

---

## 2. Model Definition — Keras Sequential/Functional vs PyTorch nn.Module

### 2.1 Sequential model

```python
# TensorFlow/Keras
from tensorflow import keras

model_tf = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(784,)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation='softmax')
])

# PyTorch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model_pt = SimpleNet()
```

**Hoặc dùng `nn.Sequential` (tương đương Keras Sequential):**

```python
model_pt = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10)
)
```

### 2.2 Custom layer/model

```python
# TensorFlow/Keras — custom layer
class MyDense(keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units),
                                 initializer='random_normal')
        self.b = self.add_weight(shape=(self.units,),
                                 initializer='zeros')

    def call(self, inputs):
        return tf.matmul(inputs, self.w) + self.b

# PyTorch — custom module
class MyLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return x @ self.weight + self.bias
```

**Tham khảo AIBook:** Chapter 12, Lesson 12.5 "Custom Layers" — MyDense, LayerNorm

---

## 3. Training Loop — `model.fit()` vs Explicit Loop

### 3.1 TensorFlow/Keras — `model.fit()`

```python
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    batch_size=32,
    epochs=10,
    validation_data=(x_val, y_val),
    callbacks=[keras.callbacks.EarlyStopping(patience=3)]
)
```

### 3.2 PyTorch — Explicit training loop

```python
import torch.optim as optim

model = SimpleNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training loop
for epoch in range(10):
    model.train()  # set to training mode (affects Dropout, BatchNorm)

    for batch_x, batch_y in train_loader:
        # Forward pass
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        # Backward pass
        optimizer.zero_grad()  # clear previous gradients
        loss.backward()        # compute gradients
        optimizer.step()       # update parameters

    # Validation
    model.eval()  # set to evaluation mode
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # disable gradient computation
        for batch_x, batch_y in val_loader:
            outputs = model(batch_x)
            val_loss += criterion(outputs, batch_y).item()
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    val_loss /= len(val_loader)
    val_acc = 100 * correct / total
    print(f"Epoch {epoch+1}: val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%")
```

**Khác biệt quan trọng:**
- Keras: `model.fit()` tự động xử lý batching, gradient, validation
- PyTorch: phải viết explicit loop — linh hoạt hơn nhưng verbose hơn
- PyTorch cần `model.train()` / `model.eval()` để switch mode (Dropout, BatchNorm)
- PyTorch cần `torch.no_grad()` khi inference/validation để tiết kiệm memory

**Tham khảo AIBook:** Chapter 12, Lesson 12.7 "Custom Training Loop" — TensorFlow custom loop tương tự; Lesson 12.10 "Fashion MNIST Custom Training Loop"

---

## 4. Data Loading — `tf.data.Dataset` vs PyTorch `DataLoader`

### 4.1 TensorFlow — `tf.data.Dataset`

```python
# Từ numpy arrays
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_ds = train_ds.shuffle(10000).batch(32).prefetch(tf.data.AUTOTUNE)

# Từ files (CSV, TFRecord...)
train_ds = tf.data.experimental.make_csv_dataset(
    'train.csv', batch_size=32, label_name='target'
)

# Iterator
for batch_x, batch_y in train_ds:
    # batch_x: tf.Tensor, batch_y: tf.Tensor
    pass
```

### 4.2 PyTorch — `Dataset` + `DataLoader`

```python
from torch.utils.data import Dataset, DataLoader

# Custom Dataset
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# DataLoader
train_dataset = MyDataset(x_train, y_train)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,  # parallel data loading
    pin_memory=True  # faster GPU transfer
)

# Iterator
for batch_x, batch_y in train_loader:
    # batch_x: torch.Tensor, batch_y: torch.Tensor
    pass
```

**Khác biệt quan trọng:**
- TensorFlow: `tf.data.Dataset` — functional API, chain methods
- PyTorch: `Dataset` (định nghĩa `__len__`, `__getitem__`) + `DataLoader` (batching, shuffling, multiprocessing)
- PyTorch `num_workers` > 0 cho phép parallel data loading (rất quan trọng cho performance)
- PyTorch `pin_memory=True` tăng tốc transfer CPU → GPU

**Tham khảo AIBook:** Chapter 13, Lessons 13.1–13.5 — `tf.data` basics, CSV pipeline, performance patterns, TFRecord

---

## 5. Model Saving & Loading

### 5.1 TensorFlow/Keras

```python
# Save entire model (architecture + weights + optimizer state)
model.save('model.keras')  # hoặc 'model.h5', 'saved_model/'

# Load
model = keras.models.load_model('model.keras')

# Save only weights
model.save_weights('weights.h5')
model.load_weights('weights.h5')

# SavedModel format (production)
model.save('saved_model/')
loaded = keras.models.load_model('saved_model/')
```

### 5.2 PyTorch

```python
# Save model state_dict (recommended)
torch.save(model.state_dict(), 'model_weights.pth')

# Load
model = SimpleNet()
model.load_state_dict(torch.load('model_weights.pth'))

# Save full checkpoint (model + optimizer + epoch)
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}
torch.save(checkpoint, 'checkpoint.pth')

# Load checkpoint
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']

# Save entire model (not recommended — less flexible)
torch.save(model, 'model.pth')
model = torch.load('model.pth')
```

**Khác biệt quan trọng:**
- TensorFlow: `model.save()` lưu cả architecture + weights
- PyTorch: khuyến nghị lưu `state_dict()` (chỉ weights) — cần định nghĩa lại model class khi load
- PyTorch checkpoint thường lưu kèm optimizer state để resume training
- PyTorch file `.pth` = pickle file, có thể chứa bất cứ gì
- PyTorch 2.x: dùng `torch.save(..., weights_only=True)` để tăng bảo mật khi load checkpoint từ nguồn không tin cậy

---

## 6. GPU Usage

### 6.1 TensorFlow

```python
# Tự động detect GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# Model tự động chạy trên GPU nếu available
with tf.device('/GPU:0'):
    result = model(x)
```

### 6.2 PyTorch

```python
# Check GPU
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
print(f"Current GPU: {torch.cuda.current_device()}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")

# Move model và data to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
x = x.to(device)
y = y.to(device)

# Training loop với GPU
for batch_x, batch_y in train_loader:
    batch_x = batch_x.to(device)  # transfer to GPU
    batch_y = batch_y.to(device)

    outputs = model(batch_x)
    loss = criterion(outputs, batch_y)
    # ...

# Move back to CPU (nếu cần)
result_cpu = result.cpu().numpy()
```

**Khác biệt quan trọng:**
- TensorFlow: tự động place operations trên GPU
- PyTorch: phải explicitly move model và data bằng `.to(device)`
- PyTorch `DataLoader(pin_memory=True)` + `.to(device, non_blocking=True)` tăng tốc transfer
- PyTorch hỗ trợ multi-GPU qua `nn.DataParallel` hoặc `DistributedDataParallel`

---

## 7. Distributed Training Basics

### 7.1 TensorFlow — `tf.distribute.Strategy`

```python
# MirroredStrategy — multi-GPU trên 1 máy
strategy = tf.distribute.MirroredStrategy()

with strategy.scope():
    model = keras.Sequential([...])
    model.compile(...)

model.fit(train_ds, epochs=10)

# MultiWorkerMirroredStrategy — multi-machine
strategy = tf.distribute.MultiWorkerMirroredStrategy()
```

### 7.2 PyTorch — `DistributedDataParallel` (DDP)

```python
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# Initialize process group
dist.init_process_group(backend='nccl')  # hoặc 'gloo' cho CPU
local_rank = int(os.environ['LOCAL_RANK'])
device = torch.device(f'cuda:{local_rank}')

# Model
model = SimpleNet().to(device)
model = DDP(model, device_ids=[local_rank])

# DataLoader với DistributedSampler
train_sampler = DistributedSampler(train_dataset)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    sampler=train_sampler,
    num_workers=4
)

# Training loop
for epoch in range(10):
    train_sampler.set_epoch(epoch)  # shuffle khác nhau mỗi epoch

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Cleanup
dist.destroy_process_group()
```

**Launch DDP training:**

```bash
# PyTorch 1.9+
torchrun --nproc_per_node=4 train.py

# Hoặc dùng torch.distributed.launch (deprecated)
python -m torch.distributed.launch --nproc_per_node=4 train.py
```

**Khác biệt quan trọng:**
- TensorFlow: `tf.distribute.Strategy` — high-level API, ít code hơn
- PyTorch: `DistributedDataParallel` — low-level, linh hoạt hơn nhưng cần setup process group
- PyTorch DDP dùng `DistributedSampler` để chia data cho mỗi process
- PyTorch DDP nhanh hơn trong hầu hết case (gradient all-reduce hiệu quả)
- Với PyTorch 2.x còn có `torch.compile` để tối ưu model

**Tham khảo AIBook:** Chapter 19, Lessons 19.13–19.19 — Distributed training, multi-GPU, TPU

---

## 8. Quick Reference Table

| Thao tác | TensorFlow/Keras | PyTorch |
|---|---|---|
| Tạo tensor | `tf.constant()`, `tf.random.normal()` | `torch.tensor()`, `torch.randn()` |
| Model | `keras.Sequential()`, `keras.Model()` | `nn.Module`, `nn.Sequential()` |
| Training | `model.fit()` | Explicit loop: forward → loss → backward → step |
| Optimizer | `keras.optimizers.Adam()` | `torch.optim.Adam(model.parameters())` |
| Loss | `keras.losses.CategoricalCrossentropy()` | `nn.CrossEntropyLoss()` |
| Data | `tf.data.Dataset` | `Dataset` + `DataLoader` |
| GPU | Tự động | `.to(device)` |
| Save model | `model.save()` | `torch.save(model.state_dict())` |
| Distributed | `tf.distribute.Strategy` | `DistributedDataParallel` |
| Gradient | `tf.GradientTape()` | `loss.backward()` (autograd) |

---

## 9. Common Pitfalls khi chuyển sang PyTorch

### 9.1 Quên `optimizer.zero_grad()`

```python
# WRONG — gradients accumulate
for batch in loader:
    loss = model(batch)
    loss.backward()
    optimizer.step()

# CORRECT
for batch in loader:
    optimizer.zero_grad()  # clear gradients
    loss = model(batch)
    loss.backward()
    optimizer.step()
```

### 9.2 Quên `model.train()` / `model.eval()`

```python
# Dropout và BatchNorm hoạt động khác nhau ở train/eval mode
model.train()  # training: Dropout active, BatchNorm dùng batch stats
# ... training loop ...

model.eval()   # evaluation: Dropout inactive, BatchNorm dùng running stats
with torch.no_grad():
    # ... validation/test loop ...
```

### 9.3 Không move data to GPU

```python
# WRONG — model trên GPU nhưng data trên CPU
model = model.to('cuda')
for x, y in loader:  # x, y vẫn trên CPU
    out = model(x)  # ERROR!

# CORRECT
for x, y in loader:
    x = x.to('cuda')
    y = y.to('cuda')
    out = model(x)
```

### 9.4 `state_dict` key mismatch khi load

```python
# Nếu model architecture thay đổi, load sẽ fail
model.load_state_dict(torch.load('weights.pth'))
# RuntimeError: size mismatch for fc1.weight: copying a param with shape torch.Size([128, 784])

# Solution: check strict=False hoặc re-save weights
model.load_state_dict(torch.load('weights.pth'), strict=False)
```

### 9.5 Gradient không clear giữa train/val

```python
# WRONG — validation có gradient
for x, y in val_loader:
    out = model(x)
    loss = criterion(out, y)
    # loss.backward()  # không cần thiết, tốn memory

# CORRECT — dùng torch.no_grad()
with torch.no_grad():
    for x, y in val_loader:
        out = model(x)
        loss = criterion(out, y)
```

---

## 10. Migration Checklist

Khi migrate từ TensorFlow sang PyTorch:

- [ ] Convert `tf.Tensor` → `torch.Tensor` (numpy làm trung gian nếu cần)
- [ ] Rewrite `keras.Model` → `nn.Module` (định nghĩa `forward()`)
- [ ] Replace `model.fit()` bằng explicit training loop
- [ ] Convert `tf.data.Dataset` → PyTorch `Dataset` + `DataLoader`
- [ ] Add `.to(device)` cho model và data
- [ ] Add `optimizer.zero_grad()` trước mỗi `backward()`
- [ ] Add `model.train()` / `model.eval()` ở đúng chỗ
- [ ] Wrap validation loop bằng `torch.no_grad()`
- [ ] Save `state_dict()` thay vì entire model
- [ ] Test trên CPU trước, rồi GPU
- [ ] Nếu dùng distributed: setup `DistributedDataParallel` + `DistributedSampler`

---

## 11. Tài liệu tham khảo

- **PyTorch Official Docs:** https://pytorch.org/docs/stable/
- **PyTorch Tutorials:** https://pytorch.org/tutorials/
- **AIBook Chapter 12:** Custom Models & TensorFlow — custom training loop
- **AIBook Chapter 13:** Loading & Preprocessing Data — data pipelines
- **AIBook Chapter 19:** Training & Deploying TensorFlow at Scale — distributed training

---

**Tóm tắt:** PyTorch imperative style (explicit loop, debug dễ) vs TensorFlow declarative style (high-level API, production-ready). PyTorch linh hoạt hơn cho research, TensorFlow thuận tiện hơn cho production. Hiểu cả hai giúp bạn chọn đúng tool cho từng bài toán.
