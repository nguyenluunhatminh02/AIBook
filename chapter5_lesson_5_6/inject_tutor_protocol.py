#!/usr/bin/env python3
"""Inject Deep Learning Tutor Protocol into lesson 5.6 HTML"""
import re
import sys

FILE_PATH = "/home/kronosss2002/Desktop/AIBook/chapter5_lesson_5_6/interactive_lesson_5_6.html"

# Read file
with open(FILE_PATH, 'r', encoding='utf-8') as f:
    content = f.read()

# Check if already injected
if 'soc-tier' in content:
    print("STATUS: skipped - already injected")
    sys.exit(0)

# CSS to inject
CSS = """
/* ── Tutor Protocol: First Principles frame + Socratic questions ── */
.frame {
background: var(--surface);
border: 1px solid var(--line);
border-left: 3px solid var(--c0);
border-radius: 12px;
overflow: hidden;
margin-top: 14px;
}
.frame-row {
display: grid;
grid-template-columns: 11.5rem 1fr;
gap: 4px 16px;
padding: 11px 16px;
border-bottom: 1px solid var(--line);
font-size: 0.92rem;
line-height: 1.6;
}
.frame-row:last-child { border-bottom: none; }
.frame-k {
font-weight: 600;
font-size: 0.74rem;
text-transform: uppercase;
letter-spacing: 0.08em;
color: var(--accent);
padding-top: 3px;
}
.frame-v { color: var(--fg); min-width: 0; }
.frame-v em { color: var(--muted); font-style: normal; font-size: 0.86em; }
.socratic { display: grid; gap: 8px; margin-top: 12px; }
.soc {
background: var(--surface);
border: 1px solid var(--line);
border-radius: 10px;
padding: 10px 14px;
}
.soc summary {
cursor: pointer;
font-weight: 600;
font-size: 0.93rem;
list-style: none;
display: flex;
gap: 10px;
align-items: center;
line-height: 1.5;
}
.soc summary::-webkit-details-marker { display: none; }
.soc summary::after {
content: "+";
margin-left: auto;
font-family: "JetBrains Mono", monospace;
color: var(--muted);
font-weight: 400;
flex: none;
}
.soc[open] summary::after { content: "\\2212"; }
.soc[open] summary { margin-bottom: 8px; }
.soc-tier {
font-family: "JetBrains Mono", monospace;
font-size: 0.68rem;
background: var(--surface-2);
border: 1px solid var(--line);
border-radius: 6px;
padding: 2px 8px;
color: var(--accent);
flex: none;
letter-spacing: 0.04em;
}
.soc-a {
font-size: 0.88rem;
color: var(--muted);
line-height: 1.65;
border-left: 3px solid var(--accent);
padding-left: 12px;
margin-left: 2px;
}
.soc-a strong { color: var(--fg); }
@media (max-width: 560px) {
.frame-row { grid-template-columns: 1fr; gap: 2px; }
}
"""

# Inject CSS
content = content.replace('</style>', CSS + '</style>', 1)

# Frame content
FRAME_HTML = """
<div class="frame" role="note" aria-label="Vấn đề thực tế">
<div class="frame-row"><span class="frame-k">Vấn đề thực tế</span><span class="frame-v">Sau khi học 5 bài SVM riêng lẻ (margin, kernel, regression, dual), cần một nơi tổng hợp để kiểm tra xem mình thực sự hiểu hay chỉ đọc qua — và so sánh các estimator trong thực tế.</span></div>
<div class="frame-row"><span class="frame-k">Vì sao cần kiến thức này</span><span class="frame-v">Giúp chọn đúng estimator (LinearSVC vs SVC vs SGDClassifier), hiểu khi nào One-vs-All cần thiết, và tự chạy xác minh thay vì tin lý thuyết suông.</span></div>
<div class="frame-row"><span class="frame-k">Trước đây giải quyết thế nào</span><span class="frame-v">Đọc từng bài 5.1-5.5 rồi tự nhẩm trong đầu, hoặc chỉ chạy code mà không đối chiếu kết quả với lý thuyết.</span></div>
<div class="frame-row"><span class="frame-k">Hạn chế cách cũ</span><span class="frame-v">Không có bài tập tổng hợp để phát hiện lỗ hổng kiến thức; không biết LinearSVC và SVC cho kết quả giống nhau nhưng dùng solver khác nhau; không hiểu tại sao phải scale feature hay score ≠ probability.</span></div>
</div>
"""

# Find insertion point for frame
frame_match = re.search(r'(id="theory".*?<p class="intro prose">.*?</p>)', content, re.S)
if frame_match:
    insert_pos = frame_match.end()
    content = content[:insert_pos] + FRAME_HTML + content[insert_pos:]
else:
    # Fallback: insert after first <h2> in #theory
    theory_match = re.search(r'<section[^>]*id="theory"[^>]*>.*?<h2>', content, re.S)
    if theory_match:
        insert_pos = theory_match.end()
        content = content[:insert_pos] + FRAME_HTML + content[insert_pos:]
    else:
        print("ERROR: could not find frame insertion point")
        sys.exit(1)

# Socratic questions content
SOCRATIC_HTML = """
<h3 style="margin-top:30px">Câu hỏi Socratic — tự dẫn dắt suy luận</h3>
<p class="intro prose" style="margin-bottom:0">Không bấm đáp án ngay — thử tự trả lời từng tầng, rồi mở ra so hướng dẫn. Đây là cách một senior engineer học khi đọc paper.</p>
<div class="socratic">
<details class="soc"><summary><span class="soc-tier">Why</span>Tại sao cần review tổng hợp sau khi học 5 bài SVM riêng lẻ?</summary>
<div class="soc-a">Vì mỗi bài 5.1-5.5 chỉ cover một khía cạnh (margin, kernel, regression, dual), nhưng trong thực tế bạn phải kết hợp tất cả. Review giúp phát hiện lỗ hổng — ví dụ: bạn có thể hiểu kernel trick nhưng không biết khi nào dùng LinearSVC vs SVC.</div>
</details>
<details class="soc"><summary><span class="soc-tier">What</span>Exercise 9 so sánh 3 estimator tuyến tính cho thấy điều gì về "cùng dự đoán" vs "cùng thuật toán"?</summary>
<div class="soc-a">LinearSVC và SVC cho cùng 100% test accuracy và agreement 100% trên dataset blobs, nhưng chúng dùng solver khác nhau (liblinear vs libsvm). <strong>Dự đoán giống nhau ≠ cùng thuật toán</strong> — đây là điểm quan trọng để tránh hiểu nhầm khi đọc paper.</div>
</details>
<details class="soc"><summary><span class="soc-tier">How</span>Làm thế nào để kiểm chứng LinearSVC và SVC thực sự dùng solver khác nhau dù cho cùng kết quả?</summary>
<div class="soc-a">Đọc documentation của scikit-learn: LinearSVC dùng liblinear (tối ưu trực tiếp primal), SVC dùng libsvm (tối ưu dual). Bạn cũng có thể kiểm tra thời gian training hoặc xem support vectors — SVC lưu trữ support_vectors_, LinearSVC thì không.</div>
</details>
<details class="soc"><summary><span class="soc-tier">What if</span>Nếu thay dataset blobs bằng dataset phi tuyến, kết quả Exercise 9 có còn giống nhau không?</summary>
<div class="soc-a">Không. LinearSVC và SGDClassifier chỉ học ranh giới tuyến tính, sẽ underfit nếu data phi tuyến. SVC với kernel="linear" cũng vậy. Bạn cần chuyển sang SVC(kernel="rbf") hoặc polynomial — đây là lý do bài 5.3 giới thiệu kernel trick.</div>
</details>
<details class="soc"><summary><span class="soc-tier">Trade-offs</span>Trade-off giữa LinearSVC (nhanh, không kernel) và SVC (chậm hơn, có kernel) là gì?</summary>
<div class="soc-a">LinearSVC: O(n_samples × n_features), phù hợp dataset lớn (>100k samples), nhưng không dùng được kernel. SVC: O(n_samples² × n_features) hoặc worse, chậm với dataset lớn, nhưng linh hoạt với kernel (RBF, polynomial). Bài 5.5 giải thích dual là nền tảng của kernel trick.</div>
</details>
<details class="soc"><summary><span class="soc-tier">Failure</span>Điều gì xảy ra nếu quên StandardScaler trong pipeline SVM?</summary>
<div class="soc-a">Margin và kernel tính theo khoảng cách/tích vô hướng — feature có scale lớn sẽ nuốt feature nhỏ. Ví dụ: nếu feature 1 ∈ [0, 1000] và feature 2 ∈ [0, 1], SVM sẽ chỉ quan tâm feature 1. Kết quả: model underfit, accuracy giảm. Luôn dùng <code>make_pipeline(StandardScaler(), estimator)</code>.</div>
</details>
<details class="soc"><summary><span class="soc-tier">Verification</span>Làm thế nào để xác minh kết quả Exercise 10 (Wine OvA) là đúng?</summary>
<div class="soc-a">Chạy lại <code>python lesson_5_6_review.py</code> với seed=42, kiểm tra: accuracy 97.78% (44/45 đúng), confusion matrix chỉ 1 lỗi (class_2 → class_1), macro-F1 0.976. Nếu kết quả khác, kiểm tra lại version scikit-learn hoặc random state.</div>
</details>
<details class="soc"><summary><span class="soc-tier">Connection</span>Bài 5.6 kết nối với bài 5.3 (kernel) và 5.5 (dual) như thế nào?</summary>
<div class="soc-a">Exercise 9 dùng kernel="linear" (bài 5.3), nhưng nếu muốn xử lý data phi tuyến bạn cần RBF/polynomial. Exercise 10 dùng One-vs-All, mỗi binary classifier có thể dùng kernel khác nhau. Bài 5.5 giải thích dual và α — support vector (α &gt; 0) là nền tảng của cả SVC và kernel trick.</div>
</details>
<details class="soc"><summary><span class="soc-tier">Application</span>Khi nào dùng One-vs-All trong production?</summary>
<div class="soc-a">Khi bài toán có &gt;2 lớp và bạn muốn dùng binary classifier (SVM, logistic regression). Ví dụ: phân loại 10 loại sản phẩm, 20 loại bệnh. One-vs-All dễ implement, dễ debug (mỗi binary classifier độc lập). Nhưng nếu lớp không cân bằng, xem xét One-vs-One hoặc dùng SVC đa lớp trực tiếp.</div>
</details>
</div>
"""

# Find insertion point for socratic
# Look for <h3> containing "Tóm tắt" or "Takeaways" or "Tổng kết" in #assessment
assessment_match = re.search(r'<section[^>]*id="assessment"[^>]*>(.*?)</section>', content, re.S)
if assessment_match:
    assessment_content = assessment_match.group(1)
    # Find <h3> with "Tóm tắt" or similar
    h3_match = re.search(r'<h3[^>]*>.*?(Tóm tắt|Takeaways|Tổng kết).*?</h3>', assessment_content, re.S)
    if h3_match:
        # Insert before this h3
        insert_pos = assessment_match.start(1) + h3_match.start()
        content = content[:insert_pos] + SOCRATIC_HTML + content[insert_pos:]
    else:
        # Fallback: insert before <dl class="glossary">
        glossary_match = re.search(r'<dl class="glossary">', assessment_content)
        if glossary_match:
            insert_pos = assessment_match.start(1) + glossary_match.start()
            content = content[:insert_pos] + SOCRATIC_HTML + content[insert_pos:]
        else:
            print("ERROR: could not find socratic insertion point")
            sys.exit(1)
else:
    print("ERROR: could not find assessment section")
    sys.exit(1)

# Write file
with open(FILE_PATH, 'w', encoding='utf-8') as f:
    f.write(content)

print("STATUS: injected successfully")
print(f"Frame rows: 4")
print(f"Socratic items: 9")
print(f"Notes: Topic=Chapter 5 Review & Exercises (SVM tổng kết), anchor=primary regex for frame, fallback to h3 'Tóm tắt chương' for socratic")