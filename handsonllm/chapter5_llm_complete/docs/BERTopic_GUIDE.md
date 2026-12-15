# Optional BERTopic: book-style run

Install the full stack:

```bash
pip install -r requirements-full.txt
```

Run a modest subset first:

```bash
python scripts/05_bertopic_arxiv.py --limit 5000 --min-cluster-size 50
```

For the full book corpus (~44,949 abstracts):

```bash
python scripts/05_bertopic_arxiv.py --limit 44949 --min-cluster-size 50
```

The source notebook's core configuration is: `thenlper/gte-small`; UMAP `n_components=5`, `min_dist=0.0`, `metric='cosine'`, `random_state=42`; HDBSCAN `min_cluster_size=50`, `metric='euclidean'`, `cluster_selection_method='eom'`. The script exposes `--min-cluster-size` so you can experiment.

## Update topic representations

After `topic_model.fit_transform(docs)`, try:

```python
from bertopic.representation import MaximalMarginalRelevance, KeyBERTInspired
representation_model = {
    "MMR": MaximalMarginalRelevance(diversity=0.3),
    "KeyBERTInspired": KeyBERTInspired(),
}
topic_model.update_topics(docs, representation_model=representation_model)
```

A Flan-T5 text-generation representation block follows the pattern used in the book:

```python
from transformers import pipeline
from bertopic.representation import TextGeneration

prompt = """I have a topic that contains the following documents:
[DOCUMENTS]

The topic is described by the following keywords: '[KEYWORDS]'.

Based on the documents and keywords, what is this topic about?"""
generator = pipeline("text2text-generation", model="google/flan-t5-small")
representation_model = TextGeneration(generator, prompt=prompt, doc_length=50, tokenizer="whitespace")
topic_model.update_topics(docs, representation_model=representation_model)
```

A generative representation block can also be used to produce readable labels. Treat generated labels as candidates and validate them against representative documents. API-backed blocks may require credentials and can incur usage costs.
