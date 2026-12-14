# AIBook — Machine Learning & Deep Learning Interactive Lessons

Bộ bài học tương tác tiếng Việt dựa trên cuốn *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd Edition, Aurélien Géron).

## 📚 Nội dung

**202 bài học interactive HTML** trải dài từ chương 2 đến chương 19, bao phủ toàn bộ hành trình ML/DL:

| Chương | Chủ đề | Số bài |
|---|---|---|
| 2 | End-to-End ML Project | 6 |
| 3 | Classification | 5 |
| 4 | Training Models (Regression, GD, Regularization) | 8 |
| 5 | Support Vector Machines | 7 |
| 6 | Decision Trees | 6 |
| 7 | Ensemble Learning (RF, Boosting, Stacking) | 10 |
| 8 | Dimensionality Reduction (PCA) | 8 |
| 9 | Unsupervised Learning (Clustering, GMM) | 17 |
| 10 | Keras & ANN | 11 |
| 11 | Training Deep Neural Networks | 9 |
| 12 | Custom Models & TensorFlow | 11 |
| 13 | Loading & Preprocessing Data | 13 |
| 14 | Deep Computer Vision (CNN) | 15 |
| 15 | Processing Sequences (RNN, CNN, WaveNet) | 15 |
| 16 | NLP with RNNs & Attention | 16 |
| 17 | Generative AI (GAN, Diffusion, Autoregressive) | 8 |
| 18 | Reinforcement Learning | 17 |
| 19 | Training & Deploying TensorFlow at Scale | 22 |

## 🎯 Cấu trúc mỗi bài học

Mỗi bài đều có **5 khối chính** + **Tutor Protocol V2** đầy đủ:

1. **Theory** — Khái niệm + nền tảng toán
   - 💡 **Hiểu nhanh** (ELI5): ví dụ đời thường cho học sinh
   - 🎯 **Frame First Principles**: 4 câu hỏi (Vấn đề / Vì sao / Cách cũ / Hạn chế)
2. **Implementation** — Code Python + script chạy thật
3. **Experiment** — Lab tương tác (canvas + slider + readout)
4. **Engineering** — Production checklist + bẫy thường gặp
5. **Assessment** — Quiz + Socratic 9 tầng + Mini project

### Protocol V2 blocks (thêm vào mỗi bài)

- 🎓 **Mục tiêu bài học** (§16.2)
- 🧠 **Ba cấp độ hiểu** — ELI5 / Kỹ thuật / Engineering (§1.2)
- 🔢 **Ví dụ số nhỏ — Math Intuition** (§4)
- 📊 **Sơ đồ ASCII** data-flow (§7)
- 📝 **Bài tập vận dụng C–G** (§12)
- 🎯 **Mastery L0–L4** checklist (§17)
- 🪞 **Tự phản tư** (§16.10)

## ✨ Đặc điểm

- **Số liệu verified**: mọi con số trong bài đều lấy từ script Python chạy thật (không bịa)
- **Adversarial review**: 202 bài được 101 reviewer + 24 verifier độc lập kiểm tra kiến thức
- **202/202 PASS**: cấu trúc HTML sạch, không CJK/Turkish/placeholder
- **Tương tác**: lab có canvas, slider, select, quiz reveal, progress localStorage
- **Song ngữ**: tiếng Việt đầy đủ dấu + giữ nguyên thuật ngữ tiếng Anh

## 🚀 Cách sử dụng

Mỗi folder `chapterN_*` chứa:
- `interactive_lesson_N_M.html` — mở bằng trình duyệt để học
- `README.md` — hướng dẫn riêng của bài
- `scripts/` hoặc `*.py` — script sinh số liệu
- `*.ipynb` — notebook tái hiện experiment
- `outputs/` — hình ảnh + JSON kết quả
- `lesson_*_solutions.json` — data cho lab tương tác

```bash
# Mở bài học
cd chapter9_3
python3 -m http.server 8000
# rồi mở http://localhost:8000/interactive_lesson_9_3.html
```

## 📖 Tài liệu đi kèm

- `prompt/prompt.md` — Deep Learning Tutor Protocol V2 (19 sections)
- `standalone_scripts/` — 27 script bài tập gốc

## 🛠️ Yêu cầu

- Python 3.10+
- scikit-learn, tensorflow, matplotlib, numpy, pandas
- Xem `requirements.txt` trong từng folder

## 📄 License

Educational use. Based on *Hands-On Machine Learning* by Aurélien Géron (O'Reilly).
