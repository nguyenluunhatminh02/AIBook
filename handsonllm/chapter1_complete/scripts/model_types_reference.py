"""Print a compact reference to the model families introduced in Chapter 1."""
rows = [
    ["Bag-of-Words", "Count-based representation", "Document vector", "No text generation"],
    ["word2vec", "Dense static word embeddings", "Word vector", "No text generation"],
    ["RNN + attention", "Sequential encoder-decoder", "Contextual sequence states", "Can generate sequentially"],
    ["Transformer", "Self-attention + feedforward blocks", "Contextual token states", "Architecture family"],
    ["BERT-like", "Encoder-only", "Representation / classification", "Not designed as autoregressive generator"],
    ["GPT-like", "Decoder-only", "Next-token modeling", "Autoregressive text generation"],
]
headers = ["Approach", "Core idea", "Typical role", "Generation?"]
print(" | ".join(headers))
print("-" * 110)
for row in rows:
    print(" | ".join(row))
