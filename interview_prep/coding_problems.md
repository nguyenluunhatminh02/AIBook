# 30 bài Coding Problems chọn lọc từ NeetCode 250 cho AI Engineer
> **Tài liệu luyện phỏng vấn coding** — chọn lọc 30/250 bài từ [NeetCode 250](https://neetcode.io/practice) (dữ liệu gốc: `neetcode-250/data/problems.json`), sắp xếp theo 4 nhóm kỹ năng mà vòng phỏng vấn AI Engineer hay hỏi: **Array/String manipulation**, **Tree/Graph algorithms**, **Dynamic Programming**, **SQL queries**.
>
> Mỗi bài gồm: link LeetCode, difficulty, **AI-relevance note** (vì sao một AI Engineer cần bài này), và **solution hints** (đủ để tự giải, không spoil toàn bộ). Bài nào có thể ghép với bài học AIBook thì được đánh dấu **→ AIBook**.
---
## Mục lục
| Mục | Nhóm | Số bài | Độ khó phân bố |
|---|---|---|---|
| [I](#i--arraystring-manipulation) | Array/String manipulation | 10 | 4 Easy · 5 Medium · 1 Hard |
| [II](#ii--treegraph-algorithms) | Tree/Graph algorithms | 10 | 2 Easy · 6 Medium · 2 Hard |
| [III](#iii--dynamic-programming) | Dynamic Programming | 6 | 1 Easy · 4 Medium · 1 Hard |
| [IV](#iv--sql-queries) | SQL queries | 4 | 2 Easy · 2 Medium |
| [V](#v--lộ-trình-ôn-30-bài) | Lộ trình ôn + tham chiếu | — | — |
**Định dạng mỗi mục:**
```
### <stt>. <Tiêu đề> — <Difficulty>
- **Link:** <LeetCode>
- **AI-relevance:** <vì sao quan trọng với AI Engineer>
- **Hints:** <2–4 gợi ý tăng dần, chưa lộ lời giải đầy đủ>
- **→ AIBook:** <bài học liên quan (nếu có)>
```
**Thang độ khó:** Easy (~15–20 phút) · Medium (~25–40 phút) · Hard (~45–60 phút). Làm trong trình soạn thảo có giới hạn thời gian như phỏng vấn thật.
---
## I — Array/String manipulation
Nhóm này kiểm tra thao tác dữ liệu thô: token, log, embedding index, thống kê — nền tảng của mọi pipeline data trong AI.
### 1. Two Sum — Easy
- **Link:** https://leetcode.com/problems/two-sum/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Hashing)
- **AI-relevance:** Bài "hello world" của coding interview. Trong AI: tìm cặp index trùng khớp (ví dụ: map prediction ID ↔ ground-truth ID, dedup embedding bằng complement key). Phỏng vấn AI gần như luôn mở màn bằng bài Easy dạng này để warm-up.
- **Hints:**
1. Brute force lồng 2 vòng → O(n²). Hỏi: có cách tra "đã gặp phần tử này chưa"?
2. Dùng `HashMap<value, index>`; với mỗi `x`, kiểm tra `target - x` đã nằm trong map chưa.
3. **Lưu ý cẩn thận:** put vào map *sau* khi kiểm tra complement, nếu không sẽ tự match chính nó khi `target = 2·x`.
4. Độ phức tạp kỳ vọng: O(n) thời gian, O(n) bộ nhớ.
- **→ AIBook:** không có bài học riêng; xem `neetcode-250/pattern-cheatsheet.html` mục **Hashing**.
### 2. Valid Anagram — Easy
- **Link:** https://leetcode.com/problems/valid-anagram/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Hashing)
- **AI-relevance:** So sánh "chữ ký" của hai chuỗi — tiền đề của normalization trong NLP (kiểm tra tokenization có mất mát thông tin không, so sánh vocab đã sort). Cũng là bài test nhanh tư duy đếm tần suất (frequency counting) — kỹ năng dùng mọi nơi từ count-vectorizer đến histogram.
- **Hints:**
1. Nếu `len(s) != len(t)` → trả `False` ngay.
2. Cách 1: sort cả hai rồi so sánh — O(n log n).
3. Cách 2 (tốt hơn): đếm tần suất ký tự bằng array 26 phần tử (hoặc `Counter`) — O(n).
4. Chú ý đề bài phân biệt hoa/thường và ký tự đặc biệt (đọc kỹ constraints).
- **→ AIBook:** so sánh "chữ ký" dữ liệu liên quan normalization ở `chapter13_loading_preprocessing_tensorflow_code` (Text Vectorization & TF-IDF, lesson_13_9).
### 3. Group Anagrams — Medium
- **Link:** https://leetcode.com/problems/group-anagrams/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Hashing)
- **AI-relevance:** Gom cụm theo khóa chuẩn hóa — cùng kỹ thuật với clustering theo signature, dedup câu hỏi/FAQ trong RAG (các câu hỏi "na ná" nhau gom thành một nhóm trước khi retrieve). Tư duy "chuẩn hóa → làm khóa → gom nhóm" lặp lại rất nhiều trong data quality cho AI.
- **Hints:**
1. Mỗi anagram có cùng "chữ ký" khi sort ký tự → dùng chữ ký làm key của HashMap.
2. `key = sorted_string` (hoặc tuple tần suất 26 số); value = list các từ cùng key.
3. Độ phức tạp: O(n · k log k) với k = độ dài chuỗi tối đa.
4. Thay thế nhanh hơn: khóa là vector tần suất `"a#1b#2..."` — O(n · k).
- **→ AIBook:** dedup/clustering dữ liệu xem `chapter9_1` (Unsupervised Learning & Clustering Fundamentals — Bài 9.1).
### 4. Top K Frequent Elements — Medium
- **Link:** https://leetcode.com/problems/top-k-frequent-elements/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Heap / Hashing)
- **AI-relevance:** **Rất trực tiếp với AI:** top-k tokens, top-k retrieved documents trong RAG, top-k predictions, pruning vocab. Bài kinh điển cho câu hỏi "làm sao lấy top-k hiệu quả hơn sort toàn bộ?" — phỏng vấn system design AI cũng hỏi lại pattern này (k-th largest trong stream).
- **Hints:**
1. Bước 1: đếm tần suất bằng HashMap — O(n).
2. Bước 2a: sort theo tần suất rồi lấy k phần tử đầu — O(n log n).
3. Bước 2b (tốt hơn): Min-heap size k — O(n log k). Hoặc bucket sort theo tần suất — O(n) vì tần suất ≤ n.
4. Edge case: `k = n` (heap size = n), và đảm bảo đáp án duy nhất (đề bài guarantee).
- **→ AIBook:** beam search / top-k sampling trong `chapter16_nlp_rnns_attention_code` (16.10 Beam Search Decoder).
### 5. Longest Substring Without Repeating Characters — Medium
- **Link:** https://leetcode.com/problems/longest-substring-without-repeating-characters/
- **NeetCode topic:** `03-sliding-window` (pattern: Sliding Window)
- **AI-relevance:** Sliding window là pattern xuất hiện ở mọi nơi: context window của LLM (chuỗi token không trùng khi build n-gram), dedup trong streaming data, tính statistics trên cửa sổ thời gian. Hiểu window = hiểu cách model "nhìn" chuỗi.
- **Hints:**
1. Brute force mọi substring → O(n³) hoặc O(n²). Hỏi: khi gặp ký tự trùng, chỉ cần move left pointer, không cần reset về 0.
2. Dùng `last_seen_index` map; `left = max(left, last_seen[c] + 1)`.
3. Invariant: window `[left, right]` luôn không có ký tự trùng.
4. Độ phức tạp: O(n) thời gian, O(min(n, alphabet)) bộ nhớ.
- **→ AIBook:** tokenization & sliding windows ở `chapter15_processing_sequences_rnns_cnns_code` (15.3 Time Series Exploration & Sliding Windows) và `chapter16_nlp_rnns_attention_code` (16.0 Character Tokenization and Windows).
### 6. Minimum Window Substring — Hard
- **Link:** https://leetcode.com/problems/minimum-window-substring/
- **NeetCode topic:** `03-sliding-window` (pattern: Sliding Window)
- **AI-relevance:** Window "đủ mọi thành phần bắt buộc" — tương tự constraint satisfaction khi extract structured data từ text (mọi field bắt buộc phải xuất hiện). Cũng là bài test kỹ năng quản lý state trong window (counter + "đã thỏa mãn chưa") — kỹ năng thiết kế state machine cho parsing.
- **Hints:**
1. Đếm tần suất ký tự bắt buộc trong `t` → dictionary `need`.
2. Mở `right` dần, duy trì `have` = số loại ký tự đã đủ tần suất; khi `formed == required` thì thu `left` để tối thiểu hóa window.
3. So sánh window hiện tại với best theo độ dài.
4. Độ phức tạp: O(|s| + |t|) — mỗi con trỏ đi qua chuỗi tối đa một lần.
- **→ AIBook:** — (không có bài học trực tiếp; ôn cùng mục Sliding Window trong `neetcode-250/pattern-cheatsheet.html`).
### 7. Product of Array Except Self — Medium
- **Link:** https://leetcode.com/problems/product-of-array-except-self/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Prefix Product)
- **AI-relevance:** Prefix sum/product là kỹ thuật cốt lõi cho phép tính nhanh "tổng/ tích trên mọi đoạn" — dùng trong attention normalization, cumulative distribution, tính metrics trên sequence mà không O(n²). Bài kinh điển chứng minh bạn hiểu **precompute thay vì recompute**.
- **Hints:**
1. Không được dùng phép chia (đề bài cấm); brute force tích toàn bộ rồi chia từng phần = sai.
2. Kết quả[i] = (tích mọi phần tử TRƯỚC i) × (tích mọi phần tử SAU i).
3. Quét trái→phải tính prefix vào kết quả, rồi quét phải→ trái nhân postfix vào.
4. Độ phức tạp: O(n) thời gian, O(1) extra space (không tính output array).
- **→ AIBook:** prefix/cumulative patterns xem `chapter15_processing_sequences_rnns_cnns_code` (15.4 Naive Weekly & SARIMA Baselines — seasonal decomposition dùng cumulative stats).
### 8. Subarray Sum Equals K — Medium
- **Link:** https://leetcode.com/problems/subarray-sum-equals-k/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Prefix Sum + Hashing)
- **AI-relevance:** Đếm số đoạn con thỏa điều kiện — kỹ thuật prefix-sum + hash xuất hiện khi phân tích sequence (đếm khoảng thời gian có "anomaly score" vượt ngưỡng, segmenting time series). Đây là Medium được hỏi nhiều nhất nhóm array vì kết hợp 2 pattern.
- **Hints:**
1. Prefix sum `P[i] = sum(0..i)`; đoạn `[i..j]` có tổng `P[j] - P[i-1]`.
2. Với mỗi `P[j]`, cần đếm số `i` sao cho `P[i] = P[j] - k` → HashMap đếm tần suất prefix.
3. **Bắt buộc** put `prefix = 0` với tần suất 1 vào map từ đầu (case đoạn con bắt đầu từ index 0).
4. Độ phức tạp: O(n) thời gian, O(n) bộ nhớ.
- **→ AIBook:** — (xem pattern Hashing + Greedy trong `neetcode-250/pattern-cheatsheet.html`).
### 9. Longest Palindromic Substring — Medium
- **Link:** https://leetcode.com/problems/longest-palindromic-substring/
- **NeetCode topic:** `13-1d-dynamic-programming` (pattern: DP / Two Pointers)
- **AI-relevance:** Palindrome = symmetry check trên chuỗi; bài tập kinh điển cho "expand around center" và DP boolean 2D — hai kỹ năng cần cho sequence labeling. Ghép với NLP: phát hiện cấu trúc lặp/mirror trong text, dữ liệu augmentation bằng cách đảo chuỗi.
- **Hints:**
1. Brute force mọi substring + check palindrome → O(n³).
2. Expand around center: mỗi center (kèm 2 ký tự lẻ/chẵn) expand ra ngoài — O(n²).
3. DP 2D: `dp[i][j]` = s[i..j] palindrome nếu `s[i]==s[j]` và `dp[i+1][j-1]`; đi theo độ dài.
4. Manacher's algorithm O(n) — chỉ mention nếu phỏng vấn hỏi "có nhanh hơn không?".
- **→ AIBook:** — (ô DP 1D trước qua mục III của tài liệu này).
### 10. Encode and Decode Strings — Medium
- **Link:** https://leetcode.com/problems/encode-and-decode-strings/
- **NeetCode topic:** `01-arrays-and-hashing` (pattern: Design / Serialization)
- **AI-relevance:** **Trực tiếp với production AI:** serialize danh sách chuỗi (list of prompts, list of documents) để lưu qua API/queue. Hiểu delimiter/length-prefix encoding = hiểu cách truyền dữ liệu đa phương thức (multimodal payloads) an toàn qua network. Hay bị hỏi ở vòng coding của岗位 MLE/ML Infra.
- **Hints:**
1. Sai lầm kinh điển: join bằng `,` — dữ liệu chứa `,` sẽ hỏng; join bằng `\n` — dữ liệu chứa `\n` cũng hỏng.
2. Cách robust: length-prefix — `"5#hello"` (đọc số trước `#`, rồi đọc đúng 5 ký tự).
3. Decode phải inverse đúng từng bước; test với chuỗi rỗng, chứa delimiter, unicode.
4. Độ phức tạp: O(total length) cho cả encode và decode.
- **→ AIBook:** serialization của data pipeline xem `chapter13_loading_preprocessing_tensorflow_code` (13.4 TFRecord Raw & Compression, 13.5 tf.train.Example Parse).
---
## II — Tree/Graph algorithms
Nhóm này kiểm tra traverse có hệ thống (DFS/BFS), recursion/base case, và quản lý state — tư duy cốt lõi của search trong AI (state-space search, knowledge graph, hierarchical clustering).
### 11. Maximum Depth of Binary Tree — Easy
- **Link:** https://leetcode.com/problems/maximum-depth-of-binary-tree/
- **NeetCode topic:** `07-trees` (pattern: Tree DFS)
- **AI-relevance:** Depth = độ sâu hierarchy. Trong AI: độ sâu của parse tree, độ sâu của search tree trong MCTS/alphazero-style search, độ sâu recursion khi duyệt nested JSON của tool-calling payloads. Bài "nạp" recursion cơ bản nhất.
- **Hints:**
1. Base case: node `null` → depth 0.
2. Recursive: `1 + max(depth(left), depth(right))`.
3. Tương đương BFS level-order: mỗi vòng loop = 1 level → đếm số level.
4. Độ phức tạp: O(n) nodes, O(h) stack (h = height).
- **→ AIBook:** — (nền tảng; không bài học riêng).
### 12. Invert Binary Tree — Easy
- **Link:** https://leetcode.com/problems/invert-binary-tree/
- **NeetCode topic:** `07-trees` (pattern: Tree DFS)
- **AI-relevance:** "Mirror/symmetry operation" trên cấu trúc dữ liệu — tư duy transform structure mà không mất information, quen thuộc với data augmentation (đảo ảnh, đổi label tương ứng). Bài warm-up recursion kinh điển (người sáng lập LeetCode từng tweet đùa về nó).
- **Hints:**
1. Đảo = swap 2 con của node hiện tại, rồi recurse cho 2 con.
2. Base case: `null` → return `null`.
3. Viết cả 2 phiên bản: preorder (swap trước) và postorder (swap sau) — cả hai đều đúng.
4. Độ phức tạp: O(n) thời gian, O(h) bộ nhớ stack.
- **→ AIBook:** augmentation dữ liệu đối xứng xem `chapter14_deep_computer_vision_code` (14.4 Practical CNN with Augmentation).
### 13. Binary Tree Level Order Traversal — Medium
- **Link:** https://leetcode.com/problems/binary-tree-level-order-traversal/
- **NeetCode topic:** `07-trees` (pattern: Tree BFS)
- **AI-relevance:** BFS theo level = xử lý dữ liệu theo tầng (layer-wise processing) — cùng tinh thần với forward pass layer-by-layer trong neural net, và BFS trên graph trả về path ngắn nhất (dùng cho agent planning với frontier mở rộng từng bước). Template BFS này dùng lại cho mọi bài graph sau.
- **Hints:**
1. Dùng `Queue`, mỗi vòng lặp xử lý *đúng một level*: lấy `size = queue.size()` trước khi pop.
2. Push con trái/phải vào queue để level kế tiếp.
3. Output là list of list — mỗi inner list một level.
4. Độ phức tạp: O(n) thời gian, O(w) bộ nhớ (w = max width, có thể ~n/2).
- **→ AIBook:** — (xem pattern Tree BFS trong `neetcode-250/pattern-cheatsheet.html`).
### 14. Validate Binary Search Tree — Medium
- **Link:** https://leetcode.com/problems/validate-binary-search-tree/
- **NeetCode topic:** `07-trees` (pattern: Tree DFS + Bounds)
- **AI-relevance:** Kiểm tra *invariant* của cấu trúc dữ liệu — kỹ năng verify data structure invariant mà pipeline AI phụ thuộc (BST invariant → interval tree → efficient range query cho vector index). Hay bị hỏi kèm "chỉ check local (node < con) là không đủ, vì sao?".
- **Hints:**
1. Sai lầm kinh điển: chỉ so node với 2 con trực tiếp — cây `[5,4,6,null,null,3,7]` vẫn pass local check nhưng sai BST.
2. Mang theo bounds `(min, max)` hợp lệ cho mỗi node khi recurse: left child nhận max = node.val, right child nhận min = node.val.
3. Hoặc inorder traversal phải **strictly increasing** — check giá trị previous.
4. Dùng `long`/None bounds để xử lý edge case `val = Integer.MIN_VALUE`.
- **→ AIBook:** invariant checking khi train model xem `chapter6_1` (First Decision Tree — splitting invariant) và `chapter10_ann_keras_code`.
### 15. Lowest Common Ancestor of a BST — Medium
- **Link:** https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-search-tree/
- **NeetCode topic:** `07-trees` (pattern: Tree DFS / BST property)
- **AI-relevance:** Tìm điểm hội tụ của 2 đường dẫn — cấu trúc LCA xuất hiện khi merge 2 chuỗi/hai nguồn dữ liệu (ancestor trong phylogenetic tree của taxonomy, giao của 2 context path trong hierarchical knowledge base). Dùng BST property để tối ưu O(h) thay vì O(n).
- **Hints:**
1. General binary tree: recurse cả 2 bên; nếu cả 2 side đều trả non-null → node hiện tại là LCA.
2. BST shortcut: nếu `p.val` và `q.val` đều < `node.val` → LCA nằm ở trái; đều > → phải; ngược lại → node hiện tại là LCA.
3. Độ phức tạp BST version: O(h) — balance tree thì O(log n).
4. Đề bài guarantee p, q tồn tại trong cây — không cần xử lý "không tìm thấy".
- **→ AIBook:** — (không có bài học trực tiếp).
### 16. Serialize and Deserialize Binary Tree — Hard
- **Link:** https://leetcode.com/problems/serialize-and-deserialize-binary-tree/
- **NeetCode topic:** `07-trees` (pattern: Tree DFS / Design)
- **AI-relevance:** **Trực tiếp với ML production:** serialize model architecture / computation graph / agent state tree để lưu và gửi qua wire. Cùng kỹ thuật với `Encode and Decode Strings` nhưng áp lên cấu trúc tree có cấu trúc — phỏng vấn Senior AI hay gộp 2 bài này.
- **Hints:**
1. Serialize: preorder traversal, ghi `null` cho node rỗng (vd: `"1,2,null,null,3,4,null,null"`).
2. Deserialize: dùng iterator/queue đọc tuần tự, recursion build lại đúng cấu trúc.
3. DFS với index pointer (mutable) hoặc queue cả hai đều được — đừng dùng `int` immutable trong Java (phải array/`int[]` hoặc holder).
4. Test: cây 1 node, cây lệch hoàn toàn, cây đầy đủ, toàn `null`.
- **→ AIBook:** serialization pipeline `chapter13_loading_preprocessing_tensorflow_code` (13.5 tf.train.Example Parse); computation graph custom `chapter12_custom_models_tensorflow_code`.
### 17. Number of Islands — Medium
- **Link:** https://leetcode.com/problems/number-of-islands/
- **NeetCode topic:** `11-graphs` (pattern: Graph DFS/BFS)
- **AI-relevance:** Connected components = clustering cơ bản nhất trên grid. Liên hệ trực tiếp: segmenting ảnh (mỗi "đảo" = một object — nối với semantic segmentation), dedup dữ liệu theo connectivity (Union-Find version), và phân tích graph trong GNN. Bài graph "must-know" số 1.
- **Hints:**
1. Quét mọi cell; khi gặp `'1'` chưa visit → bắt đầu 1 component mới, DFS/BFS đánh dấu toàn bộ vùng kề (4 hướng).
2. Đánh dấu bằng cách đổi giá trị cell (`'0'`) hoặc `visited` matrix.
3. Mỗi lần DFS start = 1 island; đếm số lần start.
4. Độ phức tạp: O(m·n) thời gian, O(m·n) worst-case stack (thay iterative bằng stack nếu interviewer lo recursion depth).
- **→ AIBook:** image segmentation `chapter14_deep_computer_vision_code` (14.13 Semantic Segmentation — Mini FCN); clustering `chapter9_1`.
### 18. Rotting Oranges — Medium
- **Link:** https://leetcode.com/problems/rotting-oranges/
- **NeetCode topic:** `11-graphs` (pattern: Multi-source BFS)
- **AI-relevance:** Multi-source BFS = lan truyền đồng thời từ nhiều nguồn — cùng cơ chế với message passing trong GNN, diffusion process, và "infection"/contamination spread trong data poisoning analysis. Trả về "thời gian lan tối đa" = bottleneck path, tư duy hay dùng khi phân tích latency của distributed inference.
- **Hints:**
1. Đưa *tất cả* ô thối ban đầu vào queue cùng lúc (multi-source), mỗi ô rotty gán `time = 0`.
2. BFS từng bước, time tăng 1 mỗi level; ô tươi nào cuối cùng vẫn tươi → trả `-1`.
3. Nếu còn ô tươi ngay từ đầu nhưng không thể nhiễm → `-1`.
4. Độ phức tạp: O(m·n).
- **→ AIBook:** message passing / graph ideas trong `chapter18_reinforcement_learning_code` và `chapter9_*` (graph-based views).
### 19. Course Schedule II — Medium
- **Link:** https://leetcode.com/problems/course-schedule-ii/
- **NeetCode topic:** `11-graphs` (pattern: Topological Sort)
- **AI-relevance:** **Topological sort = thứ tự thực thi dependency** — pipeline ML không thể train layer N trước N-1, data prep phải chạy trước training, Airflow/Kubeflow DAG chính là topological order. Câu hỏi "có cycle không?" = detect deadlock trong dependency của agent/tool-calls. Một trong những bài Graph bị hỏi nhiều nhất.
- **Hints:**
1. Đề bài: `prerequisites[i] = [a, b]` nghĩa là phải học b trước a → dựng edge `b → a`.
2. Cycle → không có thứ tự hợp lệ → return `[]`.
3. Kahn's algorithm: đếm indegree, enqueue node indegree 0, giảm indegree của neighbor khi pop.
4. Alternative: DFS với 3-state (unvisited/visiting/done) — phát hiện edge quay lại "visiting" = cycle.
- **→ AIBook:** training pipeline dependencies `chapter19_training_deploying_tensorflow_at_scale_code` (TFX/Airflow-style pipelines).
### 20. Word Ladder — Hard
- **Link:** https://leetcode.com/problems/word-ladder/
- **NeetCode topic:** `11-graphs` (pattern: Graph BFS / Shortest Path)
- **AI-relevance:** Tìm chuỗi biến đổi ngắn nhất giữa 2 trạng thái — chính là formulation của **state-space search**: từ prompt A biến đổi đến prompt B, từ state s0 đến goal trong RL (`chapter18`). BFS trên implicit graph (không dựng trước, sinh neighbor on-the-fly) là kỹ năng quan trọng khi search space quá lớn để materialize.
- **Hints:**
1. Xây word set O(1) lookup; mỗi word là node, edge nếu khác đúng 1 ký tự.
2. BFS từ `beginWord`, độ dài ladder = level + 1; trả về ngay khi chạm `endWord`.
3. Tối ưu: thay vì test mọi word trong vocab (O(L·26·N)), thay từng ký tự và lookup set — hoặc dùng wildcard pattern bucket (`h*t` → list words).
4. Đừng quên `endWord` phải tồn tại trong `wordList` nếu không return 0.
- **→ AIBook:** search strategies trong `chapter18_reinforcement_learning_code` (RL = state-space search có reward); beam search `chapter16` (16.10).
---
## III — Dynamic Programming
Nhóm này kiểm tra nhận diện optimal substructure + overlapping subproblems — tư duy cốt lõi của Viterbi decoding, sequence alignment, và mọi "greedy là sai, phải nhớ kết quả con" problem.
### 21. Climbing Stairs — Easy
- **Link:** https://leetcode.com/problems/climbing-stairs/
- **NeetCode topic:** `13-1d-dynamic-programming` (pattern: DP Fibonacci)
- **AI-relevance:** Bài "entry" của DP: giống Fibonacci, chính là recurrence cơ bản xuất hiện trong count paths, probability propagation. Nếu bạn không giải được bài này bằng recurrence, mọi DP sau sẽ khó. Phỏng vấn Junior/Mid dùng nó để kiểm tra bạn có biết định nghĩa state + transition không.
- **Hints:**
1. Đến bậc `i` chỉ từ `i-1` (1 bước) hoặc `i-2` (2 bước) → `dp[i] = dp[i-1] + dp[i-2]`.
2. Base: `dp[1] = 1`, `dp[2] = 2` (hoặc `dp[0]=1, dp[1]=1`).
3. Chỉ cần 2 biến thay vì array — optimize space O(1).
4. Độ phức tạp: O(n) thời gian, O(1) bộ nhớ (optimized).
- **→ AIBook:** — (nền tảng DP; không bài học riêng).
### 22. House Robber — Medium
- **Link:** https://leetcode.com/problems/house-robber/
- **NeetCode topic:** `13-1d-dynamic-programming` (pattern: DP Linear)
- **AI-relevance:** Constraint "không chọn 2 phần tử kề" = exclusion constraint trong sequence decision — tương tự không attend 2 token trùng position, hay conflict-free scheduling của distributed jobs. Bài kinh điển để tập: *state = "đến i, chọn/không chọn"* và tổng hợp thành recurrence gọn.
- **Hints:**
1. State: `dp[i]` = max tiền cướp được xét đến nhà `i`.
2. Transition: `dp[i] = max(dp[i-1], dp[i-2] + nums[i])` — bỏ qua nhà i, hoặc cướp i (nên phải bỏ i-1).
3. Rolling 2 variables thay vì array.
4. Extension (House Robber II): nhà tròn → chia 2 case (bắt buộc bỏ đầu hoặc bỏ cuối) rồi lấy max.
- **→ AIBook:** — (xem mục II: constraint reasoning; liên hệ sequence model `chapter15_processing_sequences_rnns_cnns_code`).
### 23. Coin Change — Medium
- **Link:** https://leetcode.com/problems/coin-change/
- **NeetCode topic:** `13-1d-dynamic-programming` (pattern: DP Unbounded Knapsack)
- **AI-relevance:** "Số bước nhỏ nhất để đạt tổng" = shortest path trong unweighted-ish space, chính là formulation của decoding (minimum-cost path trong lattice của Viterbi/beam search) và resource allocation (ít nhất GPU-node nhất để phục vụ traffic). Bài DP được phỏng vấn nhiều nhất mọi thời đại.
- **Hints:**
1. State: `dp[x]` = số coin tối thiểu để tạo tổng `x`; init `dp[0]=0`, còn lại `∞`.
2. Transition: với mỗi coin `c`: `dp[x] = min(dp[x], dp[x-c] + 1)` — duyệt `x` tăng dần (unbounded) hoặc duyệt coin ở vòng ngoài.
3. Nếu `dp[amount]` vẫn `∞` → `-1`.
4. Độ phức tạp: O(amount × len(coins)).
- **→ AIBook:** — (xem mục II: shortest path; RL shortest-path `chapter18_reinforcement_learning_code`).
### 24. Longest Increasing Subsequence — Medium
- **Link:** https://leetcode.com/problems/longest-increasing-subsequence/
- **NeetCode topic:** `13-1d-dynamic-programming` (pattern: DP + Binary Search)
- **AI-relevance:** LIS trên sequence = monotonic structure tìm trong dữ liệu (trend tăng của metric qua các epoch, longest run of improving validation loss). Bài kinh điển cho kỹ thuật **patience sorting / binary search để giảm O(n²) → O(n log n)** — cùng kỹ thuật với merge và efficient retrieval. Hay bị hỏi "optimize further!".
- **Hints:**
1. DP cơ bản: `dp[i]` = LIS kết thúc tại i; `dp[i] = max(dp[j]+1)` với `j < i`, `nums[j] < nums[i]` → O(n²).
2. Tối ưu: maintain array `tails` (xếp đống); với mỗi x, binary search vị trí thay thế (lower_bound) → O(n log n).
3. `tails` không phải LIS thật (chỉ là kết quả trung gian) — nếu cần reconstruct thì cần parent pointer.
4. Số lượng LIS riêng = DP đếm kèm.
- **→ AIBook:** training curves / early stopping xem `chapter11_training_deep_neural_networks_code`.
### 25. Longest Common Subsequence — Medium
- **Link:** https://leetcode.com/problems/longest-common-subsequence/
- **NeetCode topic:** `14-2d-dynamic-programming` (pattern: DP 2D / Edit Distance family)
- **AI-relevance:** **Rất trực tiếp với NLP:** LCS đo độ tương đồng giữa 2 chuỗi — nền của ROUGE metric (đo overlap generated vs reference), diff tools, và tiền đề của edit distance (WER — Word Error Rate). Interview AI Engineer ở mảng NLP hầu như luôn chạm tới LCS/Edit Distance.
- **Hints:**
1. State 2D: `dp[i][j]` = LCS của `s1[0..i-1]` và `s2[0..j-1]`.
2. Nếu `s1[i-1] == s2[j-1]`: `dp[i][j] = dp[i-1][j-1] + 1`; else `max(dp[i-1][j], dp[i][j-1])`.
3. Base: hàng/cột 0 = 0.
4. Độ phức tạp: O(m·n) thời gian, O(m·n) bộ nhớ (optimize xuống O(min(m,n)) bằng 2 hàng nếu được hỏi).
- **→ AIBook:** text similarity & tokenization `chapter13_loading_preprocessing_tensorflow_code` (13.9 Text Vectorization & TF-IDF); `chapter16_nlp_rnns_attention_code` (16.0 Character Tokenization and Windows).
### 26. Edit Distance — Hard
- **Link:** https://leetcode.com/problems/edit-distance/
- **NeetCode topic:** `14-2d-dynamic-programming` (pattern: DP 2D)
- **AI-relevance:** **Word Error Rate (WER)** của speech recognition = edit distance / độ dài reference. Đây là bài Medium "hard-ish" được hỏi nhiều nhất ở vòng coding AI Engineer mảng NLP/speech. Hiểu nó = hiểu cách evaluate model sinh text. Hỏi thêm: "3 operation có weight khác nhau thì làm sao?" (weighted edit distance — vẫn DP tương tự).
- **Hints:**
1. State: `dp[i][j]` = min thao tác biến `word1[0..i-1]` → `word2[0..j-1]`.
2. Nếu ký tự bằng: `dp[i][j] = dp[i-1][j-1]` (không tốn thao tác).
3. Else: `min(delete = dp[i-1][j], insert = dp[i][j-1], replace = dp[i-1][j-1]) + 1`.
4. Base: `dp[i][0] = i`, `dp[0][j] = j` (xóa/chèn toàn bộ).
- **→ AIBook:** evaluation của generative model `chapter16_nlp_rnns_attention_code`; sequence-to-sequence `chapter15_processing_sequences_rnns_cnns_code` (15.1... seq2seq).
---
## IV — SQL queries
> **Lưu ý nguồn:** NeetCode 250 **không có mục SQL** (chỉ có 18 topic algorithm). 4 bài SQL dưới đây lấy từ bộ **LeetCode SQL-50 / SQL-75** (nguồn tương đương chuẩn phỏng vấn), giữ cùng định dạng để bạn luyện chung. Nếu phỏng vấn có vòng SQL, đây là mức độ được hỏi nhiều nhất cho AI Engineer (truy vấn logging, experiment data, feature store).
### 27. Combine Two Tables — Easy (SQL)
- **Link:** https://leetcode.com/problems/combine-two-tables/
- **AI-relevance:** JOIN cơ bản nhất — ghép `persons` với `addresses` tương tự ghép `predictions` với `metadata`. Mọi dashboard experiment (MLflow sync về warehouse) bắt đầu bằng INNER/LEFT JOIN. AI Engineer phải đọc được query của data team và tự truy vấn feature store.
- **Hints:**
1. Dùng `LEFT JOIN` để giữ mọi row của bảng trái kể cả khi không có match (đề bài muốn mọi `Person` xuất hiện).
2. `SELECT p.firstName, p.lastName, a.city, a.state FROM Person p LEFT JOIN Address a ON p.personId = a.personId;`
3. Phân biệt INNER (chỉ có match) vs LEFT (giữ bảng trái) vs FULL OUTER.
4. Đặt alias ngắn cho bảng, viết rõ cột cần lấy — đừng `SELECT *` trong production query.
- **→ AIBook:** — (xem thêm SQL window function tại `ai_engineer_interview/07_coding_algorithms.md`, Câu hỏi 4–5).
### 28. Employees Earning More Than Their Managers — Easy (SQL)
- **Link:** https://leetcode.com/problems/employees-earning-more-than-their-managers/
- **AI-relevance:** **Self-join** — kỹ thuật ghép bảng với chính nó, dùng khi dữ liệu có quan hệ đệ quy (manager–employee, parent–child trong taxonomy, `run_id` với `parent_run_id` của experiment lineage). Phỏng vấn SQL Junior/Mid hỏi self-join gần như chắc chắn.
- **Hints:**
1. Alias bảng 2 lần: `Employee e JOIN Employee m ON e.managerId = m.id`.
2. Điều kiện so sánh: `e.salary > m.salary`.
3. Tên output: `Employee` (đặt alias cột `AS Employee`).
4. Extension: đếm số nhân viên kiếm nhiều hơn manager theo cấp (`GROUP BY` trên self-join).
- **→ AIBook:** — (lineage/experiment tracking xem `chapter19_training_deploying_tensorflow_at_scale_code`).
### 29. Department Highest Salary — Medium (SQL)
- **Link:** https://leetcode.com/problems/department-highest-salary/
- **AI-relevance:** **GROUP BY + MAX** — "nhân viên lương cao nhất mỗi phòng ban" = "run có accuracy cao nhất mỗi model", "checkpoint tốt nhất mỗi experiment". Đây là pattern top-1-per-group kinh điển (bản simple của window function). Nhiều ứng viên viết `WHERE salary = MAX(...)` sai vì `MAX` không dùng được trong `WHERE` trực tiếp.
- **Hints:**
1. Cách 1: subquery tìm max per department rồi JOIN lại: `SELECT ... FROM Employee e JOIN (SELECT departmentId, MAX(salary) mx FROM Employee GROUP BY departmentId) t ON ...`.
2. Cách 2 (hiện đại): window `RANK() OVER (PARTITION BY departmentId ORDER BY salary DESC)` rồi lọc `rn = 1`.
3. Output: Department, Employee, Salary — đặt alias đúng đề bài.
4. Lưu ý ties: `RANK()` trả nhiều dòng bằng nhau, `ROW_NUMBER()` chỉ 1 dòng — đọc kỹ đề bài đòi gì.
- **→ AIBook:** window function SQL chi tiết `ai_engineer_interview/07_coding_algorithms.md` (Câu hỏi 4 — top-3 mỗi nhóm với `ROW_NUMBER`).
### 30. Consecutive Numbers — Medium (SQL)
- **Link:** https://leetcode.com/problems/consecutive-numbers/
- **AI-relevance:** Phát hiện **chuỗi giá trị liên tiếp trong sequence** — kỹ thuật check anomaly streak trong monitoring (GPU temp > ngưỡng 3 lần liên tiếp, metric drift nhiều consecutive steps), và nhận diện pattern lặp trong log. Dùng `LEAD()`/`LAG()` window hoặc self-join 3 lần để so `id` liên tiếp.
- **Hints:**
1. Self-join 3 alias: `l1.num = l2.num AND l2.num = l3.num` với `l2.id = l1.id + 1`, `l3.id = l2.id + 1` (id liên tiếp = consecutive trong đề bài này).
2. Hoặc window: `LEAD(num,1) OVER (ORDER BY id)`, `LEAD(num,2) OVER (ORDER BY id)` rồi so 3 cột.
3. `SELECT DISTINCT num AS ConsecutiveNums` để loại trùng.
4. Extension: chuỗi dài k (dùng 4–5 alias hoặc recursion CTE).
- **→ AIBook:** drift/anomaly monitoring `ai_engineer_interview/06_mlops.md` và `ai_engineer_interview/10_model_debugging.md`.
---
## V — Lộ trình ôn 30 bài
### Bảng tổng hợp (dùng để track tiến độ)
| # | Bài | Độ khó | Nhóm | AI-relevance chính | Trạng thái |
|---|---|---|---|---|---|
| 1 | Two Sum | Easy | Array/String | Warm-up, complement lookup | ☐ |
| 2 | Valid Anagram | Easy | Array/String | Frequency counting, chữ ký chuỗi | ☐ |
| 3 | Group Anagrams | Medium | Array/String | Chuẩn hóa → gom cụm (dedup RAG) | ☐ |
| 4 | Top K Frequent Elements | Medium | Array/String | Top-k tokens, retrieved docs | ☐ |
| 5 | Longest Substring Without Repeating | Medium | Array/String | Context window, streaming dedup | ☐ |
| 6 | Minimum Window Substring | Hard | Array/String | Constraint satisfaction trong parsing | ☐ |
| 7 | Product of Array Except Self | Medium | Array/String | Prefix precompute (attention, metrics) | ☐ |
| 8 | Subarray Sum Equals K | Medium | Array/String | Prefix sum + hash, segmenting | ☐ |
| 9 | Longest Palindromic Substring | Medium | Array/String | Expand-center / DP boolean | ☐ |
| 10 | Encode and Decode Strings | Medium | Array/String | Serialization payload production | ☐ |
| 11 | Maximum Depth of Binary Tree | Easy | Tree/Graph | Recursion nền, depth hierarchy | ☐ |
| 12 | Invert Binary Tree | Easy | Tree/Graph | Transform structure, augmentation | ☐ |
| 13 | Level Order Traversal | Medium | Tree/Graph | BFS template, layer-wise processing | ☐ |
| 14 | Validate BST | Medium | Tree/Graph | Invariant checking | ☐ |
| 15 | LCA of BST | Medium | Tree/Graph | Điểm hội tụ 2 đường dẫn | ☐ |
| 16 | Serialize and Deserialize Binary Tree | Hard | Tree/Graph | Serialize model/state tree | ☐ |
| 17 | Number of Islands | Medium | Tree/Graph | Connected components / segmentation | ☐ |
| 18 | Rotting Oranges | Medium | Tree/Graph | Multi-source BFS, diffusion | ☐ |
| 19 | Course Schedule II | Medium | Tree/Graph | Topological sort = pipeline DAG | ☐ |
| 20 | Word Ladder | Hard | Tree/Graph | State-space search ngắn nhất | ☐ |
| 21 | Climbing Stairs | Easy | DP | Entry DP, recurrence | ☐ |
| 22 | House Robber | Medium | DP | Exclusion constraint sequence | ☐ |
| 23 | Coin Change | Medium | DP | Shortest path, Viterbi-like | ☐ |
| 24 | Longest Increasing Subsequence | Medium | DP | Binary search optimize n² → n log n | ☐ |
| 25 | Longest Common Subsequence | Medium | DP | ROUGE, similarity NLP | ☐ |
| 26 | Edit Distance | Hard | DP | WER, evaluate generative text | ☐ |
| 27 | Combine Two Tables (SQL) | Easy | SQL | JOIN prediction ↔ metadata | ☐ |
| 28 | Employees > Managers (SQL) | Easy | SQL | Self-join, lineage | ☐ |
| 29 | Department Highest Salary (SQL) | Medium | SQL | Top-1-per-group, window | ☐ |
| 30 | Consecutive Numbers (SQL) | Medium | SQL | Streak anomaly detection | ☐ |
**Phân bố độ khó:** Easy 9 · Medium 18 · Hard 3.
### Đề xuất lộ trình 4 tuần
- **Tuần 1 (Array/String):** bài 1–10. Mục tiêu: mỗi bài viết được code trong ≤ 30 phút, tự trace 1 test case bằng tay. Sau mỗi bài đọc mục **Common mistakes** trong `neetcode-250/pattern-cheatsheet.html` tương ứng.
- **Tuần 2 (Tree/Graph):** bài 11–20. Bắt buộc thuộc lòng template BFS (queue + size per level) và DFS (visited set) trước khi làm bài 17–20.
- **Tuần 3 (DP):** bài 21–26. Với mỗi bài, viết ra 3 dòng: (1) state nghĩa là gì, (2) transition là gì, (3) base case. Không viết code khi chưa trả lời được 3 câu này.
- **Tuần 4 (SQL + tổng ôn):** bài 27–30, rồi làm lại 3 bài Hard (6, 16, 20, 26) trong 45 phút có thời gian. Ôn thêm window functions tại `ai_engineer_interview/07_coding_algorithms.md`.
### Liên kết với tài liệu phỏng vấn AIBook
| Tài liệu | Dùng để bổ sung khi nào |
|---|---|
| `ai_engineer_interview/07_coding_algorithms.md` | Python trivia + SQL window/HAVING chi tiết (12 câu hỏi phỏng vấn) |
| `ai_engineer_interview/04_llm_rag.md` | Sau bài 3, 4: tại sao top-k & dedup quan trọng với RAG |
| `ai_engineer_interview/05_ai_system_design.md` | Sau bài 10, 16: serialization & data flow ở scale |
| `ai_engineer_interview/06_mlops.md` | Sau bài 29, 30: monitoring metrics & experiment query |
| `neetcode-250/pattern-cheatsheet.html` | Tra 17 algorithm pattern khi không nhận ra dấu hiệu đề bài |
| `neetcode-250/data/problems.json` | Nguồn dữ liệu gốc 250 bài (title, url, difficulty, topic) |
### Bài học AIBook được tham chiếu (tổng hợp)
- `chapter13_loading_preprocessing_tensorflow_code` — Text Vectorization & TF-IDF (13.9), TFRecord serialization (13.4–13.5) → bài 2, 10, 25
- `chapter14_deep_computer_vision_code` — CNN Augmentation (14.4), Semantic Segmentation (14.13) → bài 12, 17
- `chapter15_processing_sequences_rnns_cnns_code` — Sliding Windows (15.3), seq2seq → bài 5, 9, 26
- `chapter16_nlp_rnns_attention_code` — Character Tokenization (16.0), Beam Search (16.10), Fine-tune BERT (16.14) → bài 4, 5, 25, 26
- `chapter18_reinforcement_learning_code` — State-space search, planning → bài 20, 23
- `chapter19_training_deploying_tensorflow_at_scale_code` — Pipeline dependencies, experiment lineage → bài 19, 28
- `chapter9_1` — Unsupervised clustering fundamentals → bài 3, 17
- `chapter11_training_deep_neural_networks_code` — Training curves → bài 24
---
*Thông tin metadata (title, url, difficulty, topic) của 26 bài NeetCode lấy trực tiếp từ `neetcode-250/data/problems.json` (đã xác minh với neetcode.io — xem `neetcode-250/data/VERIFICATION.md`). 4 bài SQL từ LeetCode SQL-50, ghi rõ vì ngoài phạm vi NeetCode 250.*
