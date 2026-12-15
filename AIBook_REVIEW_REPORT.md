# AIBook — Review toàn bộ repository

**Nguồn review:** `AIBook-main.zip` do người dùng tải lên.  
**Loại review:** repository-wide inventory, static checks, kiểm tra tài liệu và chạy thử một số nhóm offline.  
**Phạm vi:** 1.097 file trong archive; không phải audit thủ công từng dòng của toàn bộ 270 Python scripts hoặc xác minh runtime của toàn bộ 202 trang trong trình duyệt.

---

## 1. Kết luận điều hành

AIBook có giá trị lớn nhất ở **khối lượng học liệu, tính thực hành và khả năng học trực quan**. Nó đã vượt xa một repo ghi chú thông thường: có 202 trang bài học tương tác, code Python, notebook, output, CSV/JSON và tài liệu theo chương.

Nhưng cấu trúc hiện tại là một **collection of learning packs**, chưa phải một learning product/repository có chuẩn thống nhất. Những điểm đang cản trở việc phát hành hoặc mở rộng là:

1. Cấu trúc thư mục khác nhau giữa các chương và có nhiều bản trùng.
2. README tổng chưa đồng bộ với file thực tế và có một số tuyên bố QA không có bằng chứng đi kèm.
3. Một số HTML tham chiếu hình ảnh chưa được đóng gói.
4. Có đường dẫn tuyệt đối gắn với máy người tạo trong một số script/HTML.
5. Dependency và kiểm thử chưa có một quy trình thống nhất ở cấp root.
6. Người học chưa có một trang chủ duy nhất để tìm bài, xem prerequisites và theo dõi tiến độ xuyên chương.

**Đánh giá định tính:**

| Khía cạnh | Điểm tham khảo | Nhận xét |
|---|---:|---|
| Độ rộng và giá trị nội dung | 8.5/10 | Bao phủ nhiều phần của ML/DL, có bài tập và ví dụ thực hành. |
| Trải nghiệm bài học đơn lẻ | 8/10 | HTML tương tác, song ngữ, có quiz, canvas/slider và progress. |
| Chất lượng thực hành code | 7.5/10 | Nhiều script chạy được; chất lượng/khả năng chạy khác nhau tùy chương. |
| Tính tái lập | 6.5/10 | Có seed, output và README, nhưng environment, data và output artifacts chưa đồng nhất. |
| Tổ chức repository | 5.5/10 | Nhiều kiểu cấu trúc và bản trùng, thiếu catalog chung. |
| QA tự động | 5/10 | Có static checks nhưng thiếu CI và test suite thống nhất. |
| Sẵn sàng phát hành như sản phẩm | 5.5/10 | Cần sửa discoverability, asset packaging, versioning và QA trước. |

**Tổng thể:** khoảng **7/10 với vai trò kho học liệu cá nhân**, khoảng **5.5/10 nếu định phát hành như một sản phẩm học tập công khai, ổn định và dễ cài đặt**. Đây là đánh giá chuyên môn định tính, không phải điểm benchmark.

---

## 2. Inventory đã xác nhận

| Loại | Số lượng |
|---|---:|
| Tổng file | 1.097 |
| Interactive lesson HTML (`interactive_lesson_*.html`) | 202 |
| Python files | 270 |
| Jupyter notebooks | 104 |
| Markdown files | 82 |
| Requirements files | 67 |
| HTML tổng cộng | 209 |
| Dung lượng sau giải nén | khoảng 87 MB |

202 lesson HTML được chia từ Chapter 2 đến Chapter 19. Có thêm 5 trang chapter overview và 2 trang HTML khác nên tổng HTML là 209.

### Phân bố 202 interactive lessons theo file thực tế

| Chương | Số trang `interactive_lesson_*.html` |
|---:|---:|
| 2 | 6 |
| 3 | 5 |
| 4 | 8 |
| 5 | 6 |
| 6 | 6 |
| 7 | 10 |
| 8 | 8 |
| 9 | 15 |
| 10 | 11 |
| 11 | 9 |
| 12 | 11 |
| 13 | 13 |
| 14 | 15 |
| 15 | 15 |
| 16 | 16 |
| 17 | 8 |
| 18 | 17 |
| 19 | 23 |
| **Tổng** | **202** |

Lưu ý: đây là số file theo pattern tên, không khẳng định mọi trang có cùng mức độ hoàn thiện hoặc cùng loại bài học.

---

## 3. Những điểm mạnh đáng giữ

### 3.1. Đã có một lượng nội dung thực sự đáng kể

- Bao phủ các chủ đề từ classical ML đến deep learning, NLP, computer vision, reinforcement learning và scale/deployment.
- Nhiều bài không dừng ở định nghĩa: có code, output, hình ảnh, metrics, quiz và mini-experiments.
- Có tài liệu tiếng Việt nhưng giữ thuật ngữ tiếng Anh; đây là lựa chọn phù hợp cho tài liệu kỹ thuật.
- Các chương 2–9 có nhiều ví dụ ML cổ điển dùng dataset nhỏ, thuận tiện cho người học chạy local.

### 3.2. Có tư duy tái lập và trung thực về kết quả

Một số README tách rõ:
- dữ liệu tổng hợp offline và dữ liệu gốc tải từ nguồn ngoài;
- kết quả thực nghiệm đo thật và expected output minh họa;
- lab đã chạy được và lab chỉ được kiểm tra cú pháp;
- metric chỉ áp dụng cho seed/split cụ thể, không phải bảo đảm chung.

Đặc biệt, Chapter 17 có tài liệu ghi rõ TensorFlow training chưa được chạy trong build environment. Đây là cách làm tốt và nên áp dụng nhất quán toàn repo.

### 3.3. Có nhiều hình thức học

- HTML độc lập có thể mở trên trình duyệt.
- Notebook phù hợp học cell-by-cell.
- Python script tiện chạy lại thí nghiệm.
- CSV/JSON/PNG giúp đối chiếu kết quả và xem dữ liệu.
- Một số bài có slider, quiz, canvas và lưu tiến độ bằng localStorage.

Nên giữ hướng **static-first/offline-friendly** này; không cần vội biến toàn bộ dự án thành một SPA lớn.

---

## 4. Findings — vấn đề cần xử lý

### P0 — Cần sửa trước khi phát hành bản public

#### 4.1. 13 tham chiếu ảnh cục bộ không tồn tại trong archive

Static scan phát hiện **13 lượt tham chiếu ảnh bị thiếu**, thuộc các trang:

- Chapter 10: `interactive_lesson_10_1.html`, `interactive_lesson_10_2.html` → output `outputs/chapter10/00_neurons_activations_backprop.png`.
- Chapter 11: `interactive_lesson_11_2.html`, `11_4.html`, `11_7.html` → các ảnh trong `outputs/`.
- Chapter 15: `interactive_lesson_15_3.html`, `15_4.html`, `15_7.html`, `15_8.html` → `outputs/02_ridership_last_year.png`.
- Chapter 4: `chapter4_complete/lessons/lesson_4_6_logistic_regression/interactive_lesson_4_6.html` → hai ảnh trong `outputs/lesson_4_6/`.

Một số ảnh có thể được sinh khi chạy scripts; tuy nhiên chúng không có sẵn trong ZIP. Vì vậy mở HTML ngay sau khi giải nén có thể xuất hiện ảnh vỡ.

**Đề xuất:** hoặc đóng gói các ảnh đã sinh, hoặc thêm lệnh `make assets`/script build rõ ràng vào README và hiển thị fallback trong HTML khi ảnh chưa được tạo.

#### 4.2. Đường dẫn tuyệt đối của máy người tạo còn nằm trong source

Tìm thấy các path như `/home/kronosss2002/Desktop/AIBook/...` và `/mnt/data/...` trong 6 Python files, gồm:

- `chapter5_lesson_5_6/inject_tutor_protocol.py`
- `chapter5_lesson_5_6/validate_tutor_protocol.py`
- một số script trong `standalone_scripts/` cho Chapter 9.

Các đường dẫn này làm script không portable; có script sẽ không chạy trên máy khác nếu chưa sửa source.

Ngoài ra, một số terminal transcript trong HTML cũng hiển thị path từ máy người tạo. Transcript có thể chỉ mang tính minh họa, nhưng nên đổi sang path tương đối để người học không copy nhầm.

**Đề xuất:** dùng `Path(__file__).resolve().parent`, `argparse --output`, và đặt output mặc định trong thư mục `outputs/` của lesson.

#### 4.3. README tổng có số liệu không nhất quán và QA claims chưa được chứng minh

- README nói 202 interactive lessons, con số này đúng với số file `interactive_lesson_*.html`.
- Nhưng tổng các con số ở bảng chapter là **204**, không phải 202.
- Bảng chapter có một số count khác với số trang file thực tế (ví dụ Chapter 9 ghi 17 trong khi hiện có 15 trang theo pattern; Chapter 19 ghi 22 trong khi có 23).
- README nói 202 bài được 101 reviewer và 24 verifier độc lập kiểm tra, đồng thời ghi `202/202 PASS`; trong archive không thấy audit logs, report hoặc tool tái lập để kiểm chứng tuyên bố này.
- README nói không có placeholder, nhưng một số lesson chủ động hiển thị `<float>`/`<...>` hoặc ghi placeholder cho metrics chưa chạy. Đây là minh bạch về giới hạn, nhưng trái với wording của README tổng.

**Đề xuất:** sửa README tổng theo số file hiện tại; chỉ giữ claim reviewer/verifier khi có bằng chứng kiểm tra; phân biệt rõ `static validation`, `browser smoke test`, `numerical validation` và `model training verified`.

### P1 — Nên sửa trong đợt tiếp theo

#### 4.4. Cấu trúc thư mục chưa có một convention thống nhất

Hiện có nhiều kiểu:

- `chapter2_complete/`, `chapter3_complete/`, `chapter4_complete/`, `chapter5_complete/`;
- Chapter 6 và 7 tách thành nhiều folder `chapter6_1`, `chapter7_1`, ...;
- Chapter 8 và 9 cũng tách mỗi lesson thành một thư mục;
- Chapter 10–16, 18–19 gom vào một folder theo chương;
- Chapter 17 dùng `lessons/`, `notebooks/`, `outputs/` và runner riêng.

Cũng có các bản trùng hoặc legacy như `chapter4_lesson_4_1/` song song với Chapter 4 complete, và các thư mục Chapter 5 cũ song song `chapter5_complete/`.

Điều này làm khó việc tìm source of truth, dọn bản cũ và tự động build toàn repo.

**Đề xuất:** chọn một convention chuẩn cho từng chapter/lesson; thêm manifest ghi rõ `canonical`, `legacy`, `generated` và `optional`.

#### 4.5. Chưa có trang chủ/catalog cho toàn bộ 202 bài

Hiện chỉ có một số chapter overview; không có root-level `index.html` hoặc catalog chung cho toàn repo. Người học phải biết folder và tên file mới tìm được bài.

**Đề xuất:** tạo một AIBook Home page với:
- danh sách Chapter 2–19;
- search theo tiêu đề/keyword;
- lọc theo chủ đề và prerequisite;
- trạng thái `not started / in progress / completed`;
- liên kết đến HTML, notebook, script, README;
- nhãn `offline`, `needs download`, `TensorFlow`, `GPU`, `cloud`.

#### 4.6. Notebook coverage không đồng đều

Có 104 notebooks, nhưng các folder Chapter 10–16, 18 và 19 chủ yếu có Python scripts + HTML, không có notebook tương ứng. 74 notebook hiện không có saved outputs; điều này không sai nếu muốn người học tự chạy, nhưng cần phân biệt rõ với executed notebooks.

4 notebooks thiếu cell `id` theo metadata mới của nbformat. `nbformat` hiện vẫn đọc được, nhưng phát sinh `MissingIDFieldWarning` và có thể trở thành lỗi ở phiên bản tương lai.

**Đề xuất:**
- thêm stable cell IDs cho 4 notebooks còn thiếu;
- đặt tên rõ `source notebook` và `executed notebook`;
- không bắt buộc commit output nặng cho tất cả notebook, nhưng ghi rõ notebook chưa thực thi trong môi trường đóng gói;
- cân nhắc bổ sung notebook cho các chương 10–16, 18–19 nếu notebook là định dạng học chính thức.

#### 4.7. Dependency management bị phân mảnh

Có 67 requirements files và nhiều kiểu quản lý:
- một số chương chia core/TensorFlow/tuning;
- một số gộp một requirements;
- một số có optional cloud/serving/quantization;
- versions thường là lower-bound (`>=`) hoặc thậm chí không pin (`tensorflow`).

Vì TensorFlow, Keras, PyTorch, Transformers, Gymnasium, cloud SDK và TFLite có compatibility matrix khác nhau, một môi trường chung khó bảo đảm chạy tất cả.

**Đề xuất:** không nhất thiết ép một requirements toàn repo. Thay vào đó:
- chuẩn hóa theo profile `core`, `tensorflow`, `pytorch-hf`, `rl`, `cloud`;
- thêm lock file đã resolve cho từng profile/Python version;
- ghi `Python support matrix` của từng chapter;
- test lệnh cài đặt trong CI hoặc container.

#### 4.8. Automated testing chưa được tổ chức ở cấp repository

Chỉ phát hiện một thư mục `tests/` trong Chapter 17. `chapter17_complete/validate_package.py` chạy được; `python tests/self_test.py` cũng pass. Tuy nhiên `pytest -q tests/self_test.py` báo `no tests ran` vì file dùng `main()` thay vì các hàm `test_*`.

Không thấy root-level CI workflow, `pyproject.toml`, test runner chung hoặc validator toàn repo.

**Đề xuất:** tạo `tools/validate_repo.py` và workflow CI chạy tối thiểu:
1. compile toàn bộ Python;
2. nbformat validate tất cả notebook + check cell IDs;
3. parse/syntax-check JavaScript;
4. kiểm tra local HTML/Markdown links và ảnh;
5. pytest cho pure NumPy/Scikit-Learn helpers;
6. smoke-test một nhóm lessons nhẹ;
7. đánh dấu TensorFlow/GPU/cloud tests là optional matrix, không giả vờ đã chạy nếu thiếu runtime.

#### 4.9. Bản lab có output tĩnh cần có nhãn nhất quán

Nhiều trang HTML sử dụng JSON/metrics được Python tính trước rồi nhúng vào HTML; các slider thay đổi visualization/readout trên dữ liệu đã tính trước. Đây là mô hình hoàn toàn hợp lý cho trang học offline.

Tuy nhiên, người học cần biết rõ:
- phần nào là tính toán thật trong browser;
- phần nào là precomputed Python output;
- phần nào chỉ là minh họa công thức;
- phần nào chưa có metrics vì TensorFlow/cloud chưa chạy.

**Đề xuất:** dùng một nhãn thống nhất ở mỗi lab: `LIVE IN BROWSER`, `PRECOMPUTED FROM PYTHON`, `ILLUSTRATIVE`, `NOT RUN IN BUILD ENVIRONMENT`.

### P2 — Cải thiện chất lượng và khả năng mở rộng

#### 4.10. Generated artifacts đang trộn với source

ZIP có các model `.joblib`, `.keras`, memory-mapped `.mmap`, ZIP lồng và output sinh từ lần chạy cũ. Một số artifact có ích để tái lập, nhưng các artifact tạm hoặc môi trường-specific làm repo nặng và dễ stale.

**Đề xuất:** phân loại output thành:
- `reference_outputs/`: small outputs có chủ đích để so sánh;
- `generated/`: output được tạo sau khi chạy, không commit;
- `artifacts/`: model cần thiết cho demo, có version/hash;
- `cache/`: luôn ignore.

#### 4.11. License chưa rõ ràng

README root ghi `License: Educational use`, nhưng không có LICENSE file. Đây chưa phải một license tiêu chuẩn mô tả người khác được phép copy, sửa, phân phối code như thế nào.

**Đề xuất:** chọn license cho phần code do dự án tự viết (ví dụ MIT/Apache-2.0 nếu phù hợp); ghi rõ nội dung/ảnh/đoạn trích từ sách có bản quyền vẫn thuộc chủ sở hữu tương ứng; không dùng câu “based on the book” như một license thay thế.

#### 4.12. Chapter 19 deployment lab cần cảnh báo security nổi bật hơn

Docker Compose hiện publish REST/gRPC ports ra host và Nginx demo không cấu hình TLS/auth. README đã có ghi cấu hình scale là lab tối giản, chưa có TLS/auth/observability nâng cao.

Điều này chấp nhận được cho local learning, nhưng nên đặt cảnh báo ngay cạnh lệnh `docker compose up`, tránh người học triển khai nguyên trạng lên public server.

---

## 5. Những kiểm tra đã thực hiện

### Static checks

| Check | Kết quả |
|---|---|
| Python AST/compile trên 270 `.py` | 0 syntax errors |
| Notebook JSON/nbformat trên 104 `.ipynb` | 104/104 đọc và validate được |
| Inline JavaScript syntax trên 206 script blocks | 0 syntax errors |
| HTML duplicate IDs | Không phát hiện |
| Local missing HTML assets | 13 ảnh tham chiếu bị thiếu |
| Notebook cell IDs | 4 notebooks có cell thiếu ID |
| Hard-coded absolute path trong `.py` | 6 source files |
| Secret-like assignments theo regex đơn giản | Không phát hiện; đây không thay thế secret scanner chuyên dụng |

### Runtime smoke tests đã thực hiện

- Chapter 2 offline project: chạy hoàn tất.
- Chapter 3 offline runner: chạy hoàn tất với thread limits; dùng `sklearn digits` preview cho offline mode.
- Chapter 4 all-lessons runner: chạy hoàn tất.
- Chapter 5 all-offline runner: chạy hoàn tất.
- Chapter 6.1, Chapter 7.1, Chapter 8.1, 8.5, Chapter 9.1 và 9.9: smoke test chạy thành công.
- Chapter 17: `validate_package.py` pass và `python tests/self_test.py` pass.

### Những gì chưa được xác minh

- Không chạy toàn bộ 270 Python scripts end-to-end.
- Không chạy full TensorFlow training cho Chapter 10–19 vì môi trường audit không cài TensorFlow.
- Không xác minh mọi dataset/model download hoặc cloud action.
- Không thực hiện browser end-to-end test thành công cho toàn bộ 202 trang; JS syntax đã được kiểm tra nhưng không đồng nghĩa mọi interaction đã được kiểm chứng.
- Không thực hiện full mathematical peer review từng công thức trong tất cả lessons.

---

## 6. Brainstorm — hướng phát triển AIBook thành sản phẩm học tập

### Ý tưởng A — AIBook Learning Portal (ưu tiên cao nhất)

Một trang Home duy nhất, không cần backend ở phiên bản đầu:
- chapter map;
- search bài học;
- bộ lọc topic, độ khó, prerequisite;
- tiến độ học bằng localStorage;
- nút mở lesson HTML / notebook / script;
- biểu tượng dependency và runtime requirement.

**Lợi ích:** giảm thời gian tìm bài; biến 202 file rời thành một trải nghiệm có lộ trình.

### Ý tưởng B — Lesson metadata schema

Mỗi lesson có một `lesson.yaml` hoặc JSON metadata chuẩn:

```yaml
id: ch05.lesson03
chapter: 5
title: Nonlinear SVM Classification
level: intermediate
prerequisites:
  - ch05.lesson01
  - ch05.lesson02
assets:
  html: interactive_lesson_5_3.html
  notebook: lesson_5_3_nonlinear_svm.ipynb
  script: lesson_5_3_nonlinear_svm.py
runtime:
  profile: core-ml
  network_required: false
validation:
  python_syntax: passed
  notebook_execution: passed
  browser_smoke: not_run
```

Sau đó tự sinh catalog, manifest và README index từ metadata này.

### Ý tưởng C — Reproducible Experiment Contract

Mỗi output JSON/CSV nên chứa provenance:

- dataset/source và số samples;
- split/seed;
- Python + library versions;
- command tạo output;
- timestamp/build id;
- trạng thái `measured`, `simulated`, `precomputed`, `not_run`.

Điều này giải quyết rủi ro số liệu cũ bị nhầm thành kết quả mới.

### Ý tưởng D — Shared HTML design system

Giữ nguyên khả năng mỗi bài là một HTML độc lập, nhưng chia sẻ template/CSS/JS cho:
- header, chapter breadcrumb, navigation;
- progress tracking;
- quiz component;
- code panel;
- chart/canvas helpers;
- accessibility states.

Tránh sửa thủ công 202 file mỗi khi muốn đổi theme hoặc Tutor Protocol.

### Ý tưởng E — Local AI Tutor mode (sau khi nền tảng vững)

- Tạo `ask about this lesson` với context chỉ lấy từ lesson hiện tại.
- Hỏi Socratic, yêu cầu người học dự đoán output trước khi reveal.
- Sinh thêm bài tập cùng difficulty.
- Cho phép lưu câu hỏi sai vào spaced-repetition list.

Không nên làm AI backend trước khi catalog, lesson metadata và QA được chuẩn hóa; nếu không sẽ nhân số lượng nội dung thiếu nhất quán.

---

## 7. Roadmap đề xuất

### Sprint 0 — Release hygiene

1. Sửa README tổng và thống nhất cách đếm lesson.
2. Fix/đóng gói 13 ảnh đang thiếu.
3. Thay 6 script paths tuyệt đối bằng relative paths/CLI options.
4. Thêm nhãn cho precomputed và not-run outputs.
5. Thêm LICENSE rõ ràng.

### Sprint 1 — QA foundation

1. `validate_repo.py` ở root.
2. `pytest` thật cho helper functions; chuyển Chapter 17 self-test thành test functions.
3. Validate tất cả local links, images, JSON, notebooks, JS.
4. Browser smoke test cho mỗi lesson (ít nhất mở trang, kiểm tra JS exception và broken image).
5. GitHub Actions chạy static checks trên pull request.

### Sprint 2 — Repository consistency

1. Chốt canonical folder structure.
2. Gắn `lesson.yaml` metadata cho 202 bài.
3. Thêm root index/catalog.
4. Tách core/optional dependencies và tạo lock files.
5. Dọn duplicates và generated artifacts cũ.

### Sprint 3 — Learning experience

1. Chapter prerequisites và learning path.
2. Global progress dashboard.
3. Search/filter/tag.
4. Standard rubric cho bài tập và mastery.
5. AI tutor chỉ sau khi source of truth đã ổn định.

---

## 8. Thứ tự ưu tiên khuyến nghị

Nếu chỉ có thời gian làm 5 việc trước, mình chọn:

1. **Fix 13 ảnh thiếu + path tuyệt đối** — tác động trực tiếp tới người clone repo.
2. **Sửa README tổng và QA claims** — bảo vệ độ tin cậy của dự án.
3. **Thêm root catalog/index** — cải thiện trải nghiệm người học ngay lập tức.
4. **Tạo root validator + CI** — ngăn lỗi quay lại.
5. **Chuẩn hóa lesson metadata và dependency profiles** — tạo nền tảng để dự án mở rộng mà không tăng hỗn loạn.

**Không khuyến nghị:** viết lại toàn bộ frontend hoặc gom mọi package vào một dependency environment duy nhất ngay bây giờ. Giữ các HTML static và script độc lập là một lợi thế; nên chuẩn hóa bằng metadata, template và tooling trước, không phá đi khả năng chạy offline hiện có.
