# AIBook — Machine Learning & Deep Learning Interactive Lessons

Bộ bài học tương tác tiếng Việt dựa trên cuốn *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd Edition, Aurélien Géron).

## 📚 Nội dung

**201 bài học interactive HTML** (`interactive_lesson_*.html`) trải dài từ chương 2 đến chương 19, bao phủ toàn bộ hành trình ML/DL. Số bài dưới đây được đếm trực tiếp từ file theo pattern `interactive_lesson_N_M.html`:

| Chương | Chủ đề | Số bài |
|---|---|---|
| 2 | End-to-End ML Project | 6 |
| 3 | Classification | 5 |
| 4 | Training Models (Regression, GD, Regularization) | 7 |
| 5 | Support Vector Machines | 6 |
| 6 | Decision Trees | 6 |
| 7 | Ensemble Learning (RF, Boosting, Stacking) | 10 |
| 8 | Dimensionality Reduction (PCA) | 8 |
| 9 | Unsupervised Learning (Clustering, GMM) | 15 |
| 10 | Keras & ANN | 11 |
| 11 | Training Deep Neural Networks | 9 |
| 12 | Custom Models & TensorFlow | 11 |
| 13 | Loading & Preprocessing Data | 13 |
| 14 | Deep Computer Vision (CNN) | 15 |
| 15 | Processing Sequences (RNN, CNN, WaveNet) | 15 |
| 16 | NLP with RNNs & Attention | 16 |
| 17 | Generative AI (GAN, Diffusion, Autoregressive) | 8 |
| 18 | Reinforcement Learning | 17 |
| 19 | Training & Deploying TensorFlow at Scale | 23 |
| **Tổng** | | **201** |

> Lưu ý: đây là số *file* theo pattern tên; không phải mọi trang đều có cùng mức độ hoàn thiện hay cùng loại bài học. Một số bài có thể hiển thị placeholder kiểu `<chưa chạy>` cho số liệu/ metric chưa chạy được trong môi trường build — đó là nhãn trung thực, không phải lỗi render.

## 🗂 Root layout (cấu trúc thư mục gốc)

| Thành phần | Vai trò |
|---|---|
| `index.html` | Trang chủ / catalog toàn bộ bài học — mở bằng trình duyệt, không cần backend |
| `manifest.json` | Machine-readable inventory: danh sách lesson, chapter, asset, trạng thái |
| `tools/` | QA tooling cấp repo — trong đó `tools/validate_repo.py` chạy static validation |
| `requirements/` | Dependency profiles chung: `core`, `tensorflow`, `pytorch-hf`, `rl`, `cloud` (xem `requirements/README.md`); file `requirements.txt` trong từng chapter vẫn là source of truth cho chapter đó |
| `chapterN_* /` | Nội dung theo chương (HTML lesson, script, notebook, outputs, README riêng) |
| `prompt/prompt.md` | Deep Learning Tutor Protocol V2 (19 sections) |
| `standalone_scripts/` | 27 script bài tập độc lập |
| `AIBook_REVIEW_REPORT.md` | Review toàn repo: inventory, findings P0–P2, roadmap |
| `LICENSE` | MIT License cho code của dự án + book-content notice (xem mục License) |

Cấu trúc thư mục chapter chưa đồng nhất một chuẩn (một số chương gộp `chapterN_complete/`, một số tách `chapterN_M/`); xem `AIBook_REVIEW_REPORT.md` §4.4.

## ✅ Cách validate (How to validate)

Chạy static validation reproducible tại root:

```bash
python3 tools/validate_repo.py
```

Validator kiểm tra những gì **kiểm chứng được bằng tool** (xem chi tiết trong `tools/validate_repo.py`):

- **Cấu trúc 5 khối** mỗi bài: Theory / Implementation / Experiment / Engineering / Assessment
- **Frame First Principles**: đúng 4 câu hỏi (Vấn đề / Vì sao / Cách cũ / Hạn chế)
- **Socratic**: 9 tầng câu hỏi
- **EasyBox** component
- Không có ký tự CJK / Turkish / placeholder-pattern ngoài ý định
- JavaScript inline: syntax-check bằng `node --check`

## 🔍 QA — 3 tier trung thực

Dự án được kiểm theo ba tầng, mỗi tầng có phạm vi khác nhau:

**(a) Static validation — reproducible:**
Chạy `python3 tools/validate_repo.py` ở trên. Kết quả tái lập được trên bất kỳ máy nào có Python + Node.

**(b) Knowledge review — documented:**
Review kiến thức & cấu trúc toàn repo ghi trong [`AIBook_REVIEW_REPORT.md`](AIBook_REVIEW_REPORT.md) (inventory, findings P0–P2, kiểm tra đã chạy / chưa chạy).

**(c) Chưa được xác minh (NOT verified):**
- **Full browser E2E** cho toàn bộ 201 trang — JS đã syntax-check nhưng mọi interaction chưa được chạy thử trong trình duyệt hết.
- **TensorFlow training runs** cho các chương dùng TF/GPU/cloud — chưa chạy trong môi trường build.

> Ngược lại với một số draft cũ: README này **không** tuyên bố "201/201 PASS không placeholder". Một số bài chủ động hiển thị placeholder kiểu `<chưa chạy>` khi runtime chưa khả dụng — đó là minh bạch về giới hạn, và được coi là hành vi có chủ đích.

## 🏷️ Lab run-labels legend (nhãn trạng thái lab)

Mỗi lab trong bài học có thể mang một trong các nhãn sau để người học biết số liệu từ đâu tới:

| Nhãn | Nghĩa |
|---|---|
| **LIVE IN BROWSER** | Tính toán chạy thật trong trình duyệt (JS), slider/ canvas tương tác với dữ liệu thực |
| **PRECOMPUTED FROM PYTHON** | Số liệu/ output tính trước bằng script Python rồi nhúng vào HTML; slider thay đổi visualization trên dữ liệu đã tính |
| **ILLUSTRATIVE** | Chỉ minh họa công thức/ khái niệm, không phải kết quả đo |
| **NOT RUN IN BUILD ENVIRONMENT** | Chưa chạy được trong môi trường build (TF training, GPU, cloud, dataset download...) |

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

- **Số liệu có nguồn**: các con số trong lab đến từ script Python được ghi kèm (xem run-labels legend ở trên để biết lab nào đã chạy thật)
- **Tương tác**: lab có canvas, slider, select, quiz reveal, progress localStorage
- **Song ngữ**: tiếng Việt đầy đủ dấu + giữ nguyên thuật ngữ tiếng Anh
- **Offline-friendly**: mỗi bài là một HTML độc lập, mở trực tiếp bằng trình duyệt

## 🚀 Cách sử dụng

Bắt đầu từ catalog ở root:

```bash
# Mở trang chủ catalog
python3 -m http.server 8000
# rồi mở http://localhost:8000/index.html
```

Hoặc mở thẳng một bài:

```bash
cd chapter9_3
python3 -m http.server 8000
# rồi mở http://localhost:8000/interactive_lesson_9_3.html
```

Mỗi folder `chapterN_*` thường chứa:
- `interactive_lesson_N_M.html` — mở bằng trình duyệt để học
- `README.md` — hướng dẫn riêng của bài
- `scripts/` hoặc `*.py` — script sinh số liệu
- `*.ipynb` — notebook tái hiện experiment
- `outputs/` — hình ảnh + JSON kết quả
- `lesson_*_solutions.json` — data cho lab tương tác

> Một số HTML tham chiếu ảnh trong `outputs/` có thể chưa được đóng gói trong archive — nếu ảnh vỡ, chạy lại script sinh số liệu tương ứng (xem `AIBook_REVIEW_REPORT.md` §4.1).

## 📖 Tài liệu đi kèm

- `prompt/prompt.md` — Deep Learning Tutor Protocol V2 (19 sections)
- `standalone_scripts/` — 27 script bài tập gốc
- `AIBook_REVIEW_REPORT.md` — review toàn repo + roadmap
- `docs/ARTIFACTS.md` — mô tả artifact

## 🛠️ Yêu cầu

- Python 3.10+ (3.11 recommended; xem Python support matrix trong `requirements/README.md`)
- Dependency theo profile, không cài blind toàn bộ:

```bash
pip install -r requirements/core.txt        # chapters 2-9
pip install -r requirements/tensorflow.txt  # chapters 10-15, 17, 19
pip install -r requirements/rl.txt          # chapter 18
pip install -r requirements/cloud.txt       # chapter 19 cloud sections
pip install -r requirements/pytorch-hf.txt  # PyTorch + Hugging Face labs
```

- File `requirements.txt` trong từng folder chapter vẫn là source of truth khi chapter đó pin version chặt hơn.

## 📄 License

MIT — see [LICENSE](LICENSE).

Phần code, comment, cấu trúc lesson, interactive lab và tài liệu viết riêng cho repo này thuộc **MIT License**. Các đoạn trích, hình ảnh và khái niệm dịch từ *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron, O'Reilly) **không** nằm trong phạm vi MIT — bản quyền vẫn thuộc chủ sở hữu tương ứng, chỉ dùng cho mục đích giáo dục (chi tiết trong phần NOTICES của file LICENSE).
