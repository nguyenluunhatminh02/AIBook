from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
NB = ROOT / 'notebooks'
NB.mkdir(exist_ok=True)

lessons = [
('01_data_and_chunking.ipynb', 'Lesson 8.1 — Document Archive and Chunking', '''# Lesson 8.1 — Document Archive and Chunking

Chapter 8 discusses one vector per document versus multiple vectors per document, and why long texts are split into chunks. This lab uses an original 24-document offline corpus.

**Goals:** inspect the archive, compare chunk sizes and overlap, and preserve document IDs for source citations.

**Run:** the cell below executes the chunking experiment and saves `outputs/document_chunks.csv`.
''', 'from pathlib import Path\nimport subprocess, sys\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"01_data_chunking.py")], cwd=ROOT, check=True)\nimport pandas as pd\npd.read_csv(ROOT/"outputs"/"document_chunks.csv").head(12)'),
('02_dense_retrieval.ipynb', 'Lesson 8.2 — Dense Retrieval', '''# Lesson 8.2 — Dense Retrieval

Dense retrieval converts queries and documents into vectors and retrieves nearest neighbors. The book uses pretrained embeddings; this package defaults to TF-IDF + TruncatedSVD as an **offline dense-vector proxy**, not as a substitute for a pretrained semantic embedding model.

An optional adapter for `thenlper/gte-small` is included in `scripts/optional_sentence_transformer.py` and requires a model download.
''', 'from pathlib import Path\nimport subprocess, sys\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"02_dense_retrieval.py")], cwd=ROOT, check=True)'),
('03_hybrid_search_and_indexes.ipynb', 'Lesson 8.3 — Hybrid Search, Chunking and Indexes', '''# Lesson 8.3 — Hybrid Search, Chunking and Indexes

Compare BM25 lexical retrieval, dense vector retrieval, and Reciprocal Rank Fusion. Also consider the trade-offs between brute-force nearest neighbors, ANN indexes such as FAISS/Annoy, and vector databases.

The offline implementation is deliberately small and transparent.
''', 'from pathlib import Path\nimport subprocess, sys\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"03_hybrid_search.py")], cwd=ROOT, check=True)'),
('04_reranking.ipynb', 'Lesson 8.4 — Reranking', '''# Lesson 8.4 — Reranking

Reranking is a second-stage process: a first-stage retriever creates a shortlist, then a cross-encoder scores query-document pairs and reorders candidates.

The default offline script uses a **transparent heuristic**, not a trained cross-encoder. A real Sentence Transformers cross-encoder is available as an optional script and downloads model weights.
''', 'from pathlib import Path\nimport subprocess, sys\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"04_reranking.py")], cwd=ROOT, check=True)'),
('05_retrieval_evaluation.ipynb', 'Lesson 8.5 — Retrieval Evaluation', '''# Lesson 8.5 — Retrieval Evaluation

The book uses a test suite of an archive, queries, and relevance judgments. This lab computes Precision@k, Recall@k, Average Precision, MAP, MRR, and nDCG.

The judgments in this package are hand-authored for a small teaching corpus, not a published benchmark.
''', 'from pathlib import Path\nimport subprocess, sys, pandas as pd\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"05_retrieval_evaluation.py")], cwd=ROOT, check=True)\npd.read_csv(ROOT/"outputs"/"retrieval_metrics_summary.csv")'),
('06_rag_grounded_generation.ipynb', 'Lesson 8.6 — Retrieval-Augmented Generation', '''# Lesson 8.6 — Retrieval-Augmented Generation (RAG)

The basic RAG pipeline retrieves relevant passages and places them in a prompt for grounded generation. The prompt should instruct the model to use evidence, say when the evidence is insufficient, and cite source IDs.

Offline mode does **not** call a generative model: it displays retrieved evidence and builds a prompt. For local generation, see `scripts/optional_gguf_rag.py`.
''', 'from pathlib import Path\nimport subprocess, sys, json\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"06_rag_grounding.py")], cwd=ROOT, check=True)\njson.loads((ROOT/"outputs"/"rag_offline_evidence.json").read_text())'),
('07_advanced_rag.ipynb', 'Lesson 8.7 — Advanced RAG Patterns', '''# Lesson 8.7 — Advanced RAG Patterns

Chapter 8 introduces query rewriting, multi-query RAG, multi-hop RAG, query routing, and agentic RAG. The offline examples here use deterministic rules and retrieval functions; they do not pretend to be autonomous LLM agents.
''', 'from pathlib import Path\nimport subprocess, sys\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"07_advanced_rag.py")], cwd=ROOT, check=True)'),
('08_rag_evaluation_and_exercises.ipynb', 'Lesson 8.8 — RAG Evaluation and Review', '''The book discusses fluency, perceived utility, citation recall, citation precision, faithfulness, and answer relevance. Human evaluation remains important. This lab demonstrates citation-set precision/recall; it is not a full Ragas evaluator.

See `EXERCISES.md` for the full practice set and suggested answers.
''', 'from pathlib import Path\nimport subprocess, sys\nROOT=Path.cwd()\nif not (ROOT/"scripts").exists(): ROOT=ROOT.parent\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"08_rag_evaluation.py")], cwd=ROOT, check=True)\nsubprocess.run([sys.executable, str(ROOT/"scripts"/"05_retrieval_evaluation.py")], cwd=ROOT, check=True)'),
]

for filename, title, intro, run_cell in lessons:
    cells = [
        nbf.v4.new_markdown_cell(f'# {title}\n\nHands-On Large Language Models — Chapter 8.'),
        nbf.v4.new_markdown_cell(intro),
        nbf.v4.new_code_cell(run_cell),
        nbf.v4.new_markdown_cell('## Reflection\n\nExplain what the outputs mean, what assumptions the experiment makes, and what would need to change before using this method with a real corpus and pretrained LLM.'),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python', 'version': '3.10+'}}
    nbf.write(nb, NB / filename)
print(f'Created {len(lessons)} notebooks in {NB}')
