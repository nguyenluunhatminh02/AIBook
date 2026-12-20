# 07 - Câu hỏi phỏng vấn AI Engineer: Coding & Thuật toán

Coding và thuật toán vẫn là phần không thể thiếu trong phỏng vấn AI Engineer năm 2026: ứng viên không chỉ viết được model mà còn phải viết code Python sạch, truy vấn dữ liệu chính xác và phân tích độ phức tạp của pipeline. Nhiều vòng phỏng vấn giờ ghép chung coding với tình huống thực tế (log latency, feature drift, metric giảm) nên ôn phần này vừa giữ nền tảng thuật toán cũ, vừa luyện cách giải bài theo bối cảnh sản xuất.

## Câu hỏi 1 - Mutable default argument trong Python (đánh giá độ khó: 1 sao)

**Câu hỏi:** Tại sao `def append_item(item, lst=[])` lại gây bug? Sửa đúng bằng cách nào?

**Tình huống:** Bạn viết một helper ghi log các phiên thử nghiệm vào list mặc định. Chạy unit test lần đầu mọi thứ OK, nhưng đến test thứ hai list đã có sẵn dữ liệu của test thứ nhất — CI đỏ ngẫu nhiên, khó reproduce trên máy dev.

**Điểm nhà phỏng viên mong đợi:**
- Chỉ ra object list mặc định được tạo một lần lúc hàm được định nghĩa, dùng chung mọi lần gọi.
- Sửa bằng `lst=None` rồi gán `lst = []` bên trong, hoặc dùng default không mutable.
- Nêu được đây là mutable default args — lỗi kinh điển của Python.
- (Bonus) Liên hệ được pattern tương tự với cache/global state trong service AI.

**Gợi ý trả lời:**
- `[]` trong signature được evaluate đúng 1 lần khi module import → mọi call cùng reference một list.
- Fix: `def append_item(item, lst=None): if lst is None: lst = []; lst.append(item)`.
- Related pitfalls: share object qua class attribute, closure giữ biến loop.

**Câu hỏi follow-up:** Bạn dùng decorator caching `functools.lru_cache` cho hàm nhận DataFrame — có vấn đề gì không? (lru_cache hashable, DataFrame không hashable; memory leak vì cache không tự giới hạn theo kích thước dữ liệu lớn).

**Dấu hiệu sai (common wrong answers):**
- "Python copy list mặc định mỗi lần gọi" — sai hoàn toàn, đó chính là cái bẫy.
- Sửa bằng cách `lst = lst or []` nhưng không giải thích tại sao, và `lst or []` cũng nuốt mất list rỗng hợp lệ theo ý đồ khác.

## Câu hỏi 2 - Đọc hiểu snippet generator vs list (đánh giá độ khó: 1 sao)

**Câu hỏi:** Đo độ phức tạp thời gian và bộ nhớ của hai đoạn code: (a) `total = sum(x**2 for x in range(10**7))`, (b) `total = sum([x**2 for x in range(10**7)])`. Khi nào nên dùng cái nào?

**Tình huống:** Pipeline preprocessing đọc 10 triệu dòng feature từ file. Bạn thấy đồng nghiệp viết list comprehension chứa toàn bộ dữ liệu vào RAM rồi mới iterate — container của job bị OOM kill lúc 2 giờ sáng, job retry 3 lần mới qua.

**Điểm nhà phỏng viên mong đợi:**
- Cả hai O(n) thời gian; nhưng (a) O(1) bộ nhớ (generator, lazy), (b) O(n) bộ nhớ (tạo list đầy đủ).
- Nêu được generator tiết kiệm memory, sinh phần tử theo demand.
- Biết trade-off: cần traverse nhiều lần / index / len thì phải materialize list.
- Liên hệ được tới streaming data, batch size trong training.

**Gợi ý trả lời:**
- (a) generator expression → mỗi phần tử sinh rồi tiêu thụ, peak memory O(1) thêm.
- (b) list comprehension → cấp phát n phần tử trước khi `sum` chạy, peak O(n).
- Chọn generator khi single pass + dữ liệu lớn; list khi cần random access, đếm, slice.
- 10^7 số int Python ≈ hàng trăm MB nếu giữ cả list — đủ để OOM container nhỏ.

**Câu hỏi follow-up:** `sum` trên generator có chậm hơn list không? (Thường chênh lệch nhỏ so với chi phí sinh phần tử; profile bằng `%timeit` thay vì đoán. Nguyên tắc: đo trước tối ưu).

**Dấu hiệu sai:**
- Cho rằng generator nhanh hơn đáng kể trong mọi trường hợp — chỉ đúng ở khía cạnh memory, không phải speed.
- Không nêu được case phải dùng list (cần `len()`, iterate lại, shuffle).

## Câu hỏi 3 - Phân tích độ phức tạp lookup trong dict và set (đánh giá độ khó: 2 sao)

**Câu hỏi:** Bạn có 100.000 user embedding (vector 768 chiều). Code dưới đây chậm — hãy phân tích và cải thiện:

```python
seen = []
for v in embeddings:
    if v in seen:   # seen là list
        continue
    seen.append(v)
```

**Tình huống:** Job dedup embeddings chạy 45 phút trên CPU đơn. Bạn thử với numpy array và bị sai kết quả vì `in` trên 2D array trả về giá trị sai (kiểm tra theo element, không phải theo dòng). SLA của job là dưới 5 phút.

**Điểm nhà phỏng viên mong đợi:**
- `x in list` là O(n) tìm tuần tự → toàn bộ O(n²); 10^5 phần tử ≈ 5×10^9 so sánh.
- Đổi sang `set` → lookup O(1) trung bình, tổng O(n).
- Với vector numpy: cần bytes/tuple hashable, ví dụ `v.tobytes()` hoặc frozenset của tuple — cẩn thận float hashing.
- Nêu được worst case set vẫn O(n) (collision) nhưng thực tế hiếm.

**Gợi ý trả lời:**
- List membership: O(n) mỗi lần, vòng lặp n lần → O(n²) ≈ 10^10 ops, giải thích 45 phút.
- Set: `seen = set()`; `key = v.tobytes()` (hoặc round rồi tuple) → O(n) tổng.
- numpy: `np.unique(axis=0)` làm dedup theo row nhưng cũngsort O(n log n).
- Dict dùng được khi cần map key → value (ví dụ user_id → embedding).

**Câu hỏi follow-up:** Nếu key là vector float và bạn dedup bằng `tobytes()`, điểm nào phải lưu ý? (byte-level: 0.0 vs -0.0 khác bytes; NaN không bằng NaN → dedup hành vi khác kỳ vọng; nên normalize/round trước khi hash).

**Dấu hiệu sai:**
- "set lookup luôn O(1)" mà không nói trung bình / worst case.
- Dùng `np.array` làm `in` mà không biết nó kiểm tra phần tử đơn lẻ — bug silently trả False/True sai.

## Câu hỏi 4 - Window function SQL: top-N mỗi nhóm (đánh giá độ khó: 2 sao)

**Câu hỏi:** Viết SQL lấy top 3 phiên thử nghiệm có validation accuracy cao nhất cho mỗi model_name, kèm rank của nó.

**Tình huống:** Bảng `runs` (run_id, model_name, val_acc, created_at) có 2 triệu dòng từ MLflow sync về warehouse. Product manager hỏi "mỗi phiên bản model nào đang perform tốt nhất?" — bạn viết subquery lồng `LIMIT 3` sai vì chỉ lấy 3 dòng tổng thể, không phải 3 cho mỗi nhóm.

**Điểm nhà phỏng viên mong đợi:**
- Dùng `ROW_NUMBER() OVER (PARTITION BY model_name ORDER BY val_acc DESC)` rồi lọc `rn <= 3`.
- Phân biệt ROW_NUMBER / RANK / DENSE_RANK (xử lý ties).
- Nêu được vì sao `GROUP BY + LIMIT` không đủ, subquery correlated chậm hơn window.
- Đề cập index/partition cho warehouse lớn (PARTITION BY model_name, sort theo val_acc).

**Gợi ý trả lời:**
```sql
SELECT * FROM (
  SELECT run_id, model_name, val_acc,
         ROW_NUMBER() OVER (PARTITION BY model_name ORDER BY val_acc DESC) AS rn
  FROM runs
) t WHERE rn <= 3;
```
- Ties: RANK() nhảy (1,1,3), DENSE_RANK() không nhảy (1,1,2), ROW_NUMBER luôn phân biệt (1,2,3).
- Alternative: `QUALIFY` (Snowflake/BigQuery) viết gọn hơn.
- Phân tích: window sort O(n log n) mỗi partition; tránh correlated subquery O(n × nhóm).

**Câu hỏi follow-up:** Làm sao lấy top 3 nhưng vẫn gồm cả các dòng hòa điểm ở ranh giới? (Dùng `RANK()` và lọc `rank <= 3` — có thể trả về nhiều hơn 3 dòng mỗi nhóm, giải thích trade-off với business).

**Dấu hiệu sai:**
- Dùng `GROUP BY model_name` rồi `MAX(val_acc)` — chỉ lấy được 1 dòng, mất run_id.
- `LIMIT 3` đặt ngoài cùng query — chỉ top 3 toàn bảng.

## Câu hỏi 5 - Joins và GROUP BY HAVING: đếm hành vi người dùng (đánh giá độ khó: 1 sao)

**Câu hỏi:** Hai bảng: `events(user_id, event_type, ts)` và `users(user_id, country, is_active)`. Viết query: số user active mỗi quốc gia có ≥ 100 events 'purchase' trong 30 ngày gần nhất, sắp xếp giảm dần.

**Tình huống:** Dashboard retention đang lệch 12% so với số liệu backend vì team viết `COUNT(*)` sau INNER JOIN — user nhiều events bị nhân đôi bản ghi users, và subquery đếm cả user inactive. Bạn cần query đúng để đối chiếu với pipeline tính toán trên Spark.

**Điểm nhà phỏng viên mong đợi:**
- Filter thời gian và event_type trước khi join/aggregate (giảm dữ liệu sớm).
- GROUP BY country HAVING COUNT(DISTINCT user_id) >= 100 — dùng DISTINCT vì join có thể nhân bản.
- Phân biệt INNER vs LEFT join theo business (user không có events có nên hiện?).
- Nêu được HAVING filter sau aggregate, WHERE filter trước aggregate.

**Gợi ý trả lời:**
```sql
SELECT u.country, COUNT(DISTINCT e.user_id) AS n_buyers
FROM users u
JOIN events e ON e.user_id = u.user_id
WHERE u.is_active = true
  AND e.event_type = 'purchase'
  AND e.ts >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY u.country
HAVING COUNT(DISTINCT e.user_id) >= 100
ORDER BY n_buyers DESC;
```
- Nếu events đã unique theo (user_id, event_type, ts) thì COUNT(DISTINCT) có thể tối giản.
- Execution order: FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY.
- Index: (user_id), (event_type, ts) hoặc partition theo ts.

**Câu hỏi follow-up:** Số liệu từ SQL này và từ Spark job lệch nhau — bạn kiểm tra gì đầu tiên? ( múi giờ ts, filter is_active, cách đếm DISTINCT khi data bị dup, null user_id trong left join, version snapshot/late-arriving data ).

**Dấu hiệu sai:**
- Đặt `HAVING count(*) >= 100` nhưng quên filter `is_active` → đếm cả user đã churn.
- Dùng `COUNT(*)` thay `COUNT(DISTINCT user_id)` khi join nhân bản dòng.

## Câu hỏi 6 - Top-k phần tử lớn nhất (đánh giá độ khó: 2 sao)

**Câu hỏi:** Cho mảng 10 triệu số, tìm k = 100 phần tử lớn nhất. Phân tích độ phức tạp của các cách: sort toàn bộ, min-heap size k, quickselect.

**Tình huống:** Service gợi ý phải lấy top-100 candidate theo điểm score từ pool 10 triệu embeddings mỗi 5 giây. Sort toàn bộ chiếm 1.2s CPU — vượt budget p99 latency 200ms. Bạn cần chọn thuật toán và giải thích trade-off.

**Điểm nhà phỏng viên mong đợi:**
- Sort: O(n log n); heap size k: O(n log k) và memory O(k); quickselect (hoặc heapify-based): O(n) trung bình.
- Với k=100 nhỏ so với n, heap size k là lựa chọn chuẩn, memory O(k).
- Nêu được biến thể: partition nhanh rồi chỉ sort k phần tử (nlargest của heapq dùng đúng cách này).
- (Senior) Streaming/incremental: maintain min-heap khi data arrive từng phần.

**Gợi ý trả lời:**
- `sorted(arr, reverse=True)[:k]` → O(n log n), đơn giản, chấp nhận được nếu offline.
- `heapq.nlargest(k, arr)` → nội bộ dùng heap O(n log k), Python thực chất partition-style.
- Quickselect: chọn pivot, partition, chỉ recurse phía có k → trung bình O(n), worst O(n²) (tránh pivot tệ, dùng random pivot).
- Streaming: min-heap size k, mỗi phần tử so với top → O(n log k), không cần lưu hết data.

**Câu hỏi follow-up:** Nếu score có hàng triệu ties (nhiều số bằng nhau) thì top-k trả về gì? Có cần stable không? (heap nlargest không guarantee thứ tự ổn định giữa các giá trị bằng nhau; cần tie-break theo id nếu business yêu cầu deterministic).

**Dấu hiệu sai:**
- "Heap luôn O(log n) mỗi phần tử nên tổng O(n log n)" — với heap size k phải là O(n log k), quên k.
- Chọn sort vì "nhanh nhất trên mọi input" — quickselect trung bình nhanh hơn.

## Câu hỏi 7 - Merge intervals cho log timestamp (đánh giá độ khó: 2 sao)

**Câu hỏi:** Viết hàm gộp các khoảng thời gian chồng lấn: input `[[1,3],[2,6],[8,10],[15,18]]` → output `[[1,6],[8,10],[15,18]]`. Phân tích độ phức tạp.

**Tình huống:** Monitoring ghi lại các cửa sổ downtime của model server: `[[0,10],[5,20],[30,40],[35,50]]`. Team cần tính tổng downtime thật (sau khi gộp overlap) để báo cáo SLA 99.9% — nếu không gộp, báo cáo tính trùng lặp 10 phút (mỗi cặp 5 phút), số liệu sai 25% (10/40).

**Điểm nhà phỏng viên mong đợi:**
- Sort theo interval start, rồi scan một lần gộp khi `start <= current_end`.
- Độ phức tạp O(n log n) do sort, phần gộp O(n); nếu input đã sort thì O(n).
- Xử lý edge case: interval chạm nhau ([1,2],[2,3]) — gộp hay không tùy định nghĩa (touching vs overlapping).
- Liên hệ được usage: SLA window, session gap, charge-billing periods.

**Gợi ý trả lời:**
- Sort theo start: O(n log n).
- Duyệt: nếu `intervals[i][0] <= cur[1]` → `cur[1] = max(cur[1], intervals[i][1])`, else push cur.
- Chạm biên `==` nên gộp nếu business coi downtime liên tục.
- Tổng downtime = sum(end - start) sau gộp; với ví dụ downtime `[[0,10],[5,20],[30,40],[35,50]]` gộp thành `[0,20]` và `[30,50]` → 20 + 20 = 40 phút (raw 50 − 10 trùng lặp).

**Câu hỏi follow-up:** Nếu input stream đến không sort được hết trong bộ nhớ (mỗi bản ghi một dòng từ Kafka), bạn xử lý thế nào? (sort theo partition theo window thời gian, hoặc giữ sorted structure theo shard rồi merge; chấp nhận late data với watermark).

**Dấu hiệu sai:**
- Gộp mà quên sort đầu tiên — sai trên input không thứ tự.
- Ghi `cur[1] = intervals[i][1]` thay `max(...)` → mất đoạn dài hơn nếu có nested interval.

## Câu hỏi 8 - BFS/DFS: kiểm tra kết nối trong graph feature (đánh giá độ khó: 1 sao)

**Câu hỏi:** Cho danh sách cạnh của graph vô hướng, viết hàm kiểm tra node start có thể đến được target. Phân tích BFS vs DFS và độ phức tạp.

**Tình huống:** Pipeline dependency giữa 1500 feature transformations (mỗi node là một transform, cạnh là "feature này dùng output feature kia"). Khi một upstream table bị lỗi, team cần biết ngay downstream feature nào bị ảnh hưởng — một người viết DFS đệ quy trên graph sâu 2000 cấp bị `RecursionError` lúc 3 giờ sáng, cảnh báo đến muộn 40 phút.

**Điểm nhà phỏng viên mong đợi:**
- BFS/DFS đều O(V + E) với adjacency list; O(V²) với matrix.
- BFS tìm đường ngắn nhất (số hop) nếu unweighted; DFS đệ quy risk stack overflow → dùng iterative stack hoặc BFS queue.
- Nêu được queue (BFS) vs stack (DFS), visited set bắt buộc để tránh loop.
- (Senior) Topological order (Kahn) cho DAG dependency — đúng hơn BFS thuần khi graph có hướng.

**Gợi ý trả lời:**
```python
from collections import deque
def reachable(adj, start, target):
    seen = {start}; q = deque([start])
    while q:
        u = q.popleft()
        if u == target: return True
        for v in adj[u]:
            if v not in seen:
                seen.add(v); q.append(v)
    return False
```
- BFS: O(V+E) thời gian, O(V) memory; đường ngắn nhất theo số cạnh.
- DFS đệ quy: code ngắn nhưng depth ~ V → RecursionError (Python limit ~1000).
- Dependency graph: Kahn's algorithm → topo sort, đếm in-degree để tìm toàn bộ affected nodes.

**Câu hỏi follow-up:** Graph có cycle thì sao với topological sort? (Kahn: còn node in-degree > 0 sau khi dequeue → có cycle, báo lỗi dependency vòng; DFS: phát hiện back edge bằng màu xám/đen).

**Dấu hiệu sai:**
- Dùng DFS đệ quy không giới hạn depth cho graph production.
- Quên `visited` → loop vô hạn trên graph có cycle.

## Câu hỏi 9 - Vectorization numpy: sửa đoạn code chậm (đánh giá độ khó: 2 sao)

**Câu hỏi:** Đoạn code dưới chậm. Tại sao và viết lại bằng numpy vectorized:

```python
out = []
for i in range(len(a)):
    out.append(a[i] * b[i] + c[i])
```

**Tình huống:** Feature engineering tính `w*x + bias` cho 50 triệu dòng × 128 cột trong loop lồng nhau bằng pure Python — job mất 6 giờ, trong khi cùng phép tính trên GPU/BLAS chỉ mất vài phút. Bạn cần chứng minh bằng benchmark và viết lại đúng (không sai broadcasting).

**Điểm nhà phỏng viên mong đợi:**
- Loop Python có overhead per-iteration (type check, bounds check, object boxing) → O(n) nhưng hằng số lớn.
- Vectorization: `a * b + c` element-wise, O(n) với C-level loop, thường nhanh 10-100× tùy data.
- Broadcasting numpy: (n,1) + (1,m) → (n,m); chú ý shape mismatch broadcast sai lặng lẽ.
- Nêu được khi nào không vectorize được (logic phụ thuộc iteration trước, early exit) → numba/cython.

**Gợi ý trả lời:**
```python
a = np.asarray(a, dtype=np.float64)
out = a * b + c          # element-wise, C loop bên dưới
# broadcasting 2D: (n,1) * (1,m) + bias
```
- Benchmark: `%timeit` loop vs vector; n=50e6 → loop hàng chục giây-phút, vector <1s.
- dtype: float32 cho memory/throughput khi đủ precision; float64 tránh tích lũy sai số.
- Cẩn broadcasting: `a` shape (n,1), `b` shape (m,) → (n,m) — kiểm tra `np.broadcast_shapes`.

**Câu hỏi follow-up:** Kết quả vectorized khác loop 1e-9 — bạn giải thích thế nào? (float32 vs float64, thứ tự sum (pairwise vs sequential), fused multiply-add; không phải bug nếu nằm trong tolerance).

**Dấu hiệu sai:**
- Đổi loop sang list comprehension rồi khen "đã nhanh" — vẫn là Python-level loop, không phải vectorization.
- Bắt chước broadcasting mà không check shape → kết quả sai âm thầm, shape (n,m) không mong muốn.

## Câu hỏi 10 - Debug snippet: kết quả metric sai (đánh giá độ khó: 3 sao)

**Câu hỏi:** Đoạn code tính accuracy dưới đây cho kết quả 99% — quá đẹp, không tin được. Tìm bug:

```python
def accuracy(y_true, y_pred):
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
    return correct / len(y_true)

# y_true: 9900 zeros + 100 ones; y_pred: toàn zeros
acc = accuracy(y_true, y_pred)
```

**Tình huống:** Model phân loại gian lận: 1% positive. Đội deploy khoe accuracy 99% lên Slack, PM sắp bật feature cho toàn bộ user. Bạn review code và chạy nhanh confusion matrix: recall = 0, model không bắt được positive nào. Báo động trước khi ship — nếu không, ~100 giao dịch gian lận mỗi ngày lọt lưới.

**Điểm nhà phỏng viên mong đợi:**
- Nhận ra accuracy vô nghĩa với class imbalance: always-negative = 99% accuracy nhưng recall = 0.
- Đọc được y_pred toàn 0 → TN=9900, FN=100, FP=0, TP=0.
- Đề xuất metric đúng: precision/recall/F1, confusion matrix, ROC-AUC; F1 = 2PR/(P+R).
- Kiểm tra data leakage / label alignment (zip có thể cắt ngắn khi 2 list lệch độ dài — bug im lặng thứ hai).

**Gợi ý trả lời:**
- Ví dụ: P = 0/0 (định nghĩa 0), R = 0/100 = 0, F1 = 0 — không có true positive.
- Baseline majority: 99% accuracy → accuracy phải so với baseline, không nhìn độc lập.
- `zip` dừng ở list ngắn hơn → nếu y_pred ít phần tử, metric tính trên subset sai lệch — dùng assert len equal.
- Báo cáo: confusion matrix, per-class metrics, PR-AUC cho imbalance; threshold tuning thay vì argmax mặc định.

**Câu hỏi follow-up:** AUC trên 10.000 mẫu có 100 positive — confidence interval của AUC khoảng bao nhiêu? Bạn làm gì để chắc kết quả ổn định? (positive ít → CI rộng; dùng stratified k-fold, bootstrap CI, cân nhắc thu thập thêm positive thay vì tin một con số).

**Dấu hiệu sai:**
- "Accuracy 99% > 95% là ổn" — bỏ qua hoàn toàn imbalance và business cost của FN.
- Sửa bằng cách oversample rồi vẫn chỉ report accuracy — chưa chạm root cause metric sai.

## Câu hỏi 11 - Pseudocode tính AUC-ROC từ đầu (đánh giá độ khó: 3 sao)

**Câu hỏi:** Không dùng sklearn, viết pseudocode tính ROC-AUC given mảng scores và labels. AUC nghĩa gì về mặt xác suất?

**Tình huống:** Đội eval muốn metric AUC chạy trên infra nội bộ không cài scikit-learn (môi trường air-gapped). Bạn phải tự implement, và reviewer hỏi: tại sao version của bạn cho AUC = 0.5 với model random, còn bản viết tay khác cho 0.52?

**Điểm nhà phỏng viên mong đợi:**
- AUC = P(score của positive > score của negative) — probabilistic interpretation.
- Pseudocode: sort theo score giảm dần, duyệt tích lũy TPR/FPR, tính diện tích (trapezoid hoặc rank-based).
- Rank-based formula: AUC = (R_pos − n_pos(n_pos+1)/2) / (n_pos × n_neg), xử lý ties bằng rank trung bình.
- Kết nối: AUC invariant với monotonic transformation của score → dùng được với calibration khác nhau; nhưng không nói gì về calibration.

**Gợi ý trả lời:**
```
# Cách 1: tích lũy ROC
sort (score, label) theo score giảm dần
tpr = 0; fpr = 0; auc = 0; prev_tpr = 0; prev_fpr = 0
for each threshold down the scores:
    cập nhật TP, FP khi "chấp nhận" nhóm score bằng nhau
    auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2   # trapezoid
    prev_tpr = tpr; prev_fpr = fpr
```
- Ý nghĩa: với 1 positive và 1 negative lấy ngẫu nhiên, AUC = xác suất positive được chấm điểm cao hơn.
- Random model: AUC = 0.5; perfect = 1.0; worse than random < 0.5.
- Ties: nửa điểm cho cặp bằng nhau (rank average) — đây là lỗi hay gặp khi tự viết.
- Off-by-one phổ biến: quên xử lý nhóm score bằng nhau → staircase sai → AUC lệch.

**Câu hỏi follow-up:** AUC cao nhưng model vẫn không deploy được vì sao? (threshold 0.5 chưa phải optimal; precision tại operating point thấp; calibration sai — xác suất 0.9 không phải 90%; đổi business cost FN/FP làm đổi điểm cắt).

**Dấu hiệu sai:**
- Tính AUC = accuracy của argmax — hoàn toàn nhầm khái niệm.
- Sort rồi tích lũy từng dòng mà không gộp score bằng nhau → staircase sai, lệch với sklearn.

## Câu hỏi 12 - Thiết kế hàm tính F1 + tình huống threshold (đánh giá độ khó: 3 sao)

**Câu hỏi:** Viết hàm tính precision, recall, F1 từ confusion matrix. F1 = 2PR/(P+R). Khi nào F1 vô định nghĩa và xử lý ra sao?

**Tình huống:** Model phát hiện spam: sau khi chỉnh threshold từ 0.5 xuống 0.3, precision giảm từ 0.90 xuống 0.62, recall tăng từ 0.55 lên 0.88, F1 nhích từ 0.683 lên 0.727. Product muốn "tăng recall mà không giảm F1" — bạn cần trình bày trade-off bằng số liệu và đề xuất threshold theo business cost, không theo F1 mặc định.

**Điểm nhà phỏng viên mong đợi:**
- P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R) = 2TP/(2TP+FP+FN).
- Edge case: mẫu đúng nhưng TP+FP=0 (không dự đoán positive) → P convention = 0 hoặc undefined; TP+FN=0 → R undefined; cả hai rỗng → F1 theo convention.
- F1 mặc định balance P và R; nếu FN đắt hơn FP (spam miss vs false positive chặn email) → ưu tiên recall/Fβ với β>1.
- (Senior) Precision@k, PR curve chọn threshold, không tối đa F1 một cách máy móc.

**Gợi ý trả lời:**
```python
def f1_from_cm(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return p, r, (2*p*r/(p+r) if (p+r) else 0.0)
```
- Kiểm chứng số liệu tình huống: P=0.62, R=0.88 → F1 = 2×0.62×0.88/(0.62+0.88) ≈ 0.727 (khớp log).
- Threshold: vẽ PR curve, chọn điểm theo cost: minimize c_FN×FN + c_FP×FP.
- Fβ: F2 ưu tiên recall, F0.5 ưu tiên precision — giải thích β theo business.

**Câu hỏi follow-up:** Bạn so sánh 2 model: A = P 0.9/R 0.5, B = P 0.7/R 0.7. Model nào tốt hơn? (F1_A ≈ 0.643, F1_B = 0.7 → B theo F1; nhưng nếu FP tốn tiền (gây chặn nhầm) có thể chọn A — câu trả lời phải gắn với cost, không có "tốt hơn" tuyệt đối).

**Dấu hiệu sai:**
- Trả `p = tp/(tp+fp)` không guard chia cho zero → ZeroDivisionError trên production khi model dự đoán toàn negative.
- Tối đa F1 rồi kết luận "model đã tối ưu" trong khi business cost lệch mạnh giữa FP và FN.
