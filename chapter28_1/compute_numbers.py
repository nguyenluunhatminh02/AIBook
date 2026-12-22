"""
Compute verified numbers for Lesson 28.1 - Model Compression & Quantization
All numbers in the HTML must come from this script (PRECOMPUTED FROM PYTHON).

Workflow notes:
- Pruning uses torch.nn.utils.prune masks; after fine-tune, prune.remove() bakes
  real zeros so sparsity is measurable.
- INT8/INT4 PTQ weights-only is simulated (quantize->dequantize to FP32).
- PTQ with activations uses one-shot max calibration (frozen scales).
- QAT uses frozen scales + straight-through estimator (STE), 50 epochs.
"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

np.random.seed(42)
torch.manual_seed(42)

digits = load_digits()
X = digits.data.astype(np.float32)
y = digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

print("=" * 72)
print("Lesson 28.1 - Model Compression & Quantization (VERIFIED NUMBERS)")
print("=" * 72)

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
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test)

for epoch in range(50):
    optimizer.zero_grad()
    loss = criterion(model(X_train_t), y_train_t)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    baseline_acc = accuracy_score(y_test, model(X_test_t).argmax(dim=1).numpy())

total_params = sum(p.numel() for p in model.parameters())
fp32_size_bytes = total_params * 4

print(f"\n1. BASELINE MODEL (MLP 64->256->128->10)")
print(f"   Parameters: {total_params:,}")
print(f"   FP32 size: {fp32_size_bytes/1024:.2f} KB")
print(f"   Test accuracy: {baseline_acc:.4f}")

# ===== INT8 PTQ (weights only) =====
def quantize_int8(w):
    scale = np.max(np.abs(w)) / 127.0
    return np.round(w / scale).clip(-127, 127), scale

def quantize_int4(w):
    scale = np.max(np.abs(w)) / 7.0
    return np.round(w / scale).clip(-8, 7), scale

quant_model_int8 = SimpleMLP()
quant_model_int8.load_state_dict(model.state_dict())
int8_size = 0
for name, param in quant_model_int8.named_parameters():
    if 'weight' in name:
        w = param.data.numpy()
        w_q, scale = quantize_int8(w)
        param.data = torch.tensor((w_q * scale).astype(np.float32))
        int8_size += param.numel() * 1
    else:
        int8_size += param.numel() * 4

quant_model_int8.eval()
with torch.no_grad():
    int8_acc = accuracy_score(y_test, quant_model_int8(X_test_t).argmax(dim=1).numpy())

print(f"\n2. POST-TRAINING QUANTIZATION - INT8 (symmetric, per-tensor, weights only)")
print(f"   Size: {fp32_size_bytes/1024:.2f} KB -> {int8_size/1024:.2f} KB")
print(f"   Compression: {fp32_size_bytes/int8_size:.2f}x")
print(f"   Accuracy: {baseline_acc:.4f} -> {int8_acc:.4f} (delta = {baseline_acc-int8_acc:+.4f})")

# ===== INT4 PTQ (weights only) =====
quant_model_int4 = SimpleMLP()
quant_model_int4.load_state_dict(model.state_dict())
int4_size = 0
for name, param in quant_model_int4.named_parameters():
    if 'weight' in name:
        w = param.data.numpy()
        w_q, scale = quantize_int4(w)
        param.data = torch.tensor((w_q * scale).astype(np.float32))
        int4_size += int(np.ceil(param.numel() * 0.5))
    else:
        int4_size += param.numel() * 4

quant_model_int4.eval()
with torch.no_grad():
    int4_acc = accuracy_score(y_test, quant_model_int4(X_test_t).argmax(dim=1).numpy())

print(f"\n3. POST-TRAINING QUANTIZATION - INT4 (symmetric, per-tensor, weights only)")
print(f"   Size: {fp32_size_bytes/1024:.2f} KB -> {int4_size/1024:.2f} KB")
print(f"   Compression: {fp32_size_bytes/int4_size:.2f}x")
print(f"   Accuracy: {baseline_acc:.4f} -> {int4_acc:.4f} (delta = {baseline_acc-int4_acc:+.4f})")

# ===== PTQ with activations (INT4, frozen calibrated scales) =====
Q4 = 7

def fq_fixed(t, scale):
    return torch.round(t / scale).clamp(-Q4 - 1, Q4) * scale if scale > 0 else t

def calibrate_scales(m, sample):
    scales = {}
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'weight' in n:
                scales[n] = (p.abs().max() / Q4).item()
        scales['in0'] = (sample.abs().max() / Q4).item()
        h = torch.relu(m.fc1(sample))
        scales['h1'] = (h.abs().max() / Q4).item()
        h = torch.relu(m.fc2(h))
        scales['h2'] = (h.abs().max() / Q4).item()
    return scales

def eval_ptq_fixed(m, scales):
    orig = {n: p.data.clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'weight' in n:
                p.data = fq_fixed(p.data, scales[n])
        x = fq_fixed(X_test_t, scales['in0'])
        h = fq_fixed(torch.relu(m.fc1(x)), scales['h1'])
        h = fq_fixed(torch.relu(m.fc2(h)), scales['h2'])
        out = m.fc3(h)
        acc = accuracy_score(y_test, out.argmax(1).numpy())
    for n, p in m.named_parameters():
        p.data = orig[n]
    return acc

scales = calibrate_scales(model, X_train_t)
ptq4_act_acc = eval_ptq_fixed(model, scales)

print(f"\n4. PTQ INT4 WITH ACTIVATIONS (one-shot max calibration)")
print(f"   Accuracy: {baseline_acc:.4f} -> {ptq4_act_acc:.4f} (delta = {baseline_acc-ptq4_act_acc:+.4f})")

# ===== QAT (STE, frozen scales, 50 epochs) =====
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
                if 'weight' in n:
                    saved[n] = p.data.clone()
                    p.data = fq_fixed(p.data, sc[n])
        opt.zero_grad()
        x = fq_fixed(X_train_t, sc['in0'])
        h = fq_fixed(torch.relu(qm.fc1(x)), sc['h1'])
        h = fq_fixed(torch.relu(qm.fc2(h)), sc['h2'])
        out = qm.fc3(h)
        loss = criterion(out, y_train_t)
        loss.backward()
        with torch.no_grad():
            for n, p in qm.named_parameters():
                if n in saved:
                    p.data = saved[n]  # STE: restore FP32, keep grads
        opt.step()
    qm.eval()
    with torch.no_grad():
        for n, p in qm.named_parameters():
            if 'weight' in n:
                p.data = fq_fixed(p.data, sc[n])
        x = fq_fixed(X_test_t, sc['in0'])
        h = fq_fixed(torch.relu(qm.fc1(x)), sc['h1'])
        h = fq_fixed(torch.relu(qm.fc2(h)), sc['h2'])
        out = qm.fc3(h)
        return accuracy_score(y_test, out.argmax(1).numpy())

qat4_acc = qat_int4(model, epochs=50)

print(f"\n5. QUANTIZATION-AWARE TRAINING - INT4 (STE, 50 epochs)")
print(f"   Accuracy: {ptq4_act_acc:.4f} (PTQ) -> {qat4_acc:.4f} (QAT)")
print(f"   vs baseline: {baseline_acc:.4f} (QAT recovers {qat4_acc-ptq4_act_acc:+.4f} of {baseline_acc-ptq4_act_acc:.4f} drop)")

# ===== Pruning =====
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
        if hasattr(module, 'weight_mask'):
            prune.remove(module, 'weight')

def sparsity_of(m):
    nz = sum((p.abs() > 1e-6).sum().item() for p in m.parameters())
    return 1.0 - nz / total_params, nz

# Unstructured 50%
pruned_unstr = SimpleMLP()
pruned_unstr.load_state_dict(model.state_dict())
for module in pruned_unstr.modules():
    if isinstance(module, nn.Linear):
        prune.l1_unstructured(module, name='weight', amount=0.5)
finetune_with_masks(pruned_unstr, epochs=20)
bake_masks(pruned_unstr)
sp_unstr, nz_unstr = sparsity_of(pruned_unstr)
with torch.no_grad():
    pruned_unstr_acc = accuracy_score(y_test, pruned_unstr(X_test_t).argmax(dim=1).numpy())

print(f"\n6. UNSTRUCTURED PRUNING (L1 magnitude, 50%) + 20-epoch fine-tune + bake")
print(f"   Sparsity: {sp_unstr:.2%}")
print(f"   Non-zero params: {nz_unstr:,} / {total_params:,}")
print(f"   Accuracy: {baseline_acc:.4f} -> {pruned_unstr_acc:.4f} (delta = {baseline_acc-pruned_unstr_acc:+.4f})")

# Structured 20%
pruned_struct = SimpleMLP()
pruned_struct.load_state_dict(model.state_dict())
for module in pruned_struct.modules():
    if isinstance(module, nn.Linear):
        prune.ln_structured(module, name='weight', amount=0.2, n=1, dim=0)
finetune_with_masks(pruned_struct, epochs=20)
bake_masks(pruned_struct)
sp_struct, nz_struct = sparsity_of(pruned_struct)
with torch.no_grad():
    struct_acc = accuracy_score(y_test, pruned_struct(X_test_t).argmax(dim=1).numpy())

print(f"\n7. STRUCTURED PRUNING (L1 row-norm, 20% neurons) + 20-epoch fine-tune + bake")
print(f"   Sparsity: {sp_struct:.2%}")
print(f"   Non-zero params: {nz_struct:,} / {total_params:,}")
print(f"   Accuracy: {baseline_acc:.4f} -> {struct_acc:.4f} (delta = {baseline_acc-struct_acc:+.4f})")

# ===== Knowledge Distillation =====
class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

student = SmallMLP()
teacher = model
T, alpha = 3.0, 0.7
opt_s = torch.optim.Adam(student.parameters(), lr=0.001)

for epoch in range(50):
    opt_s.zero_grad()
    s_logits = student(X_train_t)
    with torch.no_grad():
        t_logits = teacher(X_train_t)
    soft_loss = nn.functional.kl_div(
        torch.log_softmax(s_logits / T, dim=1),
        torch.softmax(t_logits / T, dim=1),
        reduction='batchmean'
    ) * (T ** 2)
    hard_loss = criterion(s_logits, y_train_t)
    loss = alpha * soft_loss + (1 - alpha) * hard_loss
    loss.backward()
    opt_s.step()

student.eval()
with torch.no_grad():
    student_acc = accuracy_score(y_test, student(X_test_t).argmax(dim=1).numpy())

student_params = sum(p.numel() for p in student.parameters())
student_size = student_params * 4

print(f"\n8. KNOWLEDGE DISTILLATION (T=3.0, alpha=0.7, 50 epochs)")
print(f"   Teacher: {total_params:,} params, acc = {baseline_acc:.4f}")
print(f"   Student: {student_params:,} params, acc = {student_acc:.4f}")
print(f"   Student size: {student_size/1024:.2f} KB")
print(f"   Compression: {total_params/student_params:.2f}x")
print(f"   Accuracy retention: {student_acc/baseline_acc:.2%}")

# ===== Latency =====
def benchmark(m, X, n=200):
    m.eval()
    with torch.no_grad():
        for _ in range(10):
            m(X)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        with torch.no_grad():
            m(X)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))

lat_baseline = benchmark(model, X_test_t)
lat_int8 = benchmark(quant_model_int8, X_test_t)
lat_pruned = benchmark(pruned_unstr, X_test_t)
lat_student = benchmark(student, X_test_t)

print(f"\n9. INFERENCE LATENCY (median of 200 runs, batch = full test set)")
print(f"   Baseline FP32:      {lat_baseline:.3f} ms")
print(f"   INT8 (dequant sim): {lat_int8:.3f} ms ({lat_baseline/lat_int8:.2f}x)")
print(f"   Pruned 50% (dense): {lat_pruned:.3f} ms ({lat_baseline/lat_pruned:.2f}x)")
print(f"   Student (distill):  {lat_student:.3f} ms ({lat_baseline/lat_student:.2f}x)")

print(f"\n{'='*72}")
print(f"{'METHOD':<30} {'SIZE(KB)':<10} {'ACCURACY':<10} {'COMPRESS':<10}")
print(f"{'-'*72}")
print(f"{'Baseline (FP32)':<30} {fp32_size_bytes/1024:<10.1f} {baseline_acc:<10.4f} {'1.00x':<10}")
print(f"{'PTQ INT8 (weights)':<30} {int8_size/1024:<10.1f} {int8_acc:<10.4f} {fp32_size_bytes/int8_size:<10.2f}x")
print(f"{'PTQ INT4 (weights)':<30} {int4_size/1024:<10.1f} {int4_acc:<10.4f} {fp32_size_bytes/int4_size:<10.2f}x")
print(f"{'PTQ INT4 (w+acts)':<30} {'-':<10} {ptq4_act_acc:<10.4f} {'-':<10}")
print(f"{'QAT INT4 (w+acts)':<30} {'-':<10} {qat4_acc:<10.4f} {'-':<10}")
print(f"{'Unstructured Prune 50%':<30} {fp32_size_bytes/1024:<10.1f} {pruned_unstr_acc:<10.4f} {'sparse*':<10}")
print(f"{'Structured Prune 20%':<30} {fp32_size_bytes/1024:<10.1f} {struct_acc:<10.4f} {'sparse*':<10}")
print(f"{'Knowledge Distillation':<30} {student_size/1024:<10.1f} {student_acc:<10.4f} {total_params/student_params:<10.2f}x")
print(f"{'='*72}")

results = {
    "baseline": {
        "params": total_params,
        "size_kb": round(fp32_size_bytes / 1024, 1),
        "accuracy": round(baseline_acc, 4),
        "latency_ms": round(lat_baseline, 3),
    },
    "ptq_int8": {
        "size_kb": round(int8_size / 1024, 1),
        "compression": round(fp32_size_bytes / int8_size, 2),
        "accuracy": round(int8_acc, 4),
        "accuracy_drop": round(baseline_acc - int8_acc, 4),
        "latency_ms": round(lat_int8, 3),
    },
    "ptq_int4": {
        "size_kb": round(int4_size / 1024, 1),
        "compression": round(fp32_size_bytes / int4_size, 2),
        "accuracy": round(int4_acc, 4),
        "accuracy_drop": round(baseline_acc - int4_acc, 4),
    },
    "ptq_int4_acts": {
        "accuracy": round(ptq4_act_acc, 4),
        "accuracy_drop": round(baseline_acc - ptq4_act_acc, 4),
        "calibration": "one-shot max, frozen scales",
    },
    "qat_int4": {
        "accuracy": round(qat4_acc, 4),
        "epochs": 50,
        "lr": 0.0005,
        "recovery_vs_ptq": round(qat4_acc - ptq4_act_acc, 4),
        "drop_vs_baseline": round(baseline_acc - qat4_acc, 4),
    },
    "unstructured_pruning": {
        "amount": 0.5,
        "sparsity": round(sp_unstr, 4),
        "non_zero": nz_unstr,
        "accuracy": round(pruned_unstr_acc, 4),
        "accuracy_drop": round(baseline_acc - pruned_unstr_acc, 4),
        "latency_ms": round(lat_pruned, 3),
    },
    "structured_pruning": {
        "amount": 0.2,
        "sparsity": round(sp_struct, 4),
        "non_zero": nz_struct,
        "accuracy": round(struct_acc, 4),
        "accuracy_drop": round(baseline_acc - struct_acc, 4),
    },
    "knowledge_distillation": {
        "teacher_params": total_params,
        "teacher_accuracy": round(baseline_acc, 4),
        "student_params": student_params,
        "student_accuracy": round(student_acc, 4),
        "student_size_kb": round(student_size / 1024, 1),
        "compression": round(total_params / student_params, 2),
        "retention": round(student_acc / baseline_acc, 4),
        "temperature": T,
        "alpha": alpha,
        "latency_ms": round(lat_student, 3),
    },
    "dataset": {
        "train": len(X_train),
        "test": len(X_test),
        "features": 64,
        "classes": 10,
    },
}

with open("/home/kronosss2002/Desktop/AIBook/chapter28_1/verified_numbers.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved to verified_numbers.json")
