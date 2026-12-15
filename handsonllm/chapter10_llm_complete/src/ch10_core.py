from __future__ import annotations
import re, random
from typing import Iterable
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())

def build_vocab(texts: Iterable[str]) -> dict[str, int]:
    words = sorted({tok for text in texts for tok in tokenize(text)})
    return {"<pad>": 0, "<unk>": 1, **{w: i+2 for i, w in enumerate(words)}}

def encode_text(text: str, vocab: dict[str,int], max_len: int = 48) -> list[int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)[:max_len]]
    return ids or [1]

def pad_batch(texts: list[str], vocab: dict[str,int], max_len: int = 48, device='cpu'):
    encoded = [encode_text(t, vocab, max_len) for t in texts]
    width = max(len(x) for x in encoded)
    arr = torch.zeros((len(encoded), width), dtype=torch.long, device=device)
    for i, ids in enumerate(encoded):
        arr[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    return arr

class TinySentenceEncoder(nn.Module):
    """A tiny trainable mean-pooling bi-encoder for offline teaching only.

    It is NOT a pretrained Transformer and is not a substitute for Sentence-BERT.
    """
    def __init__(self, vocab_size: int, dim: int = 64, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=padding_idx)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.08)
        with torch.no_grad():
            self.embedding.weight[padding_idx].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).float().unsqueeze(-1)
        vectors = self.embedding(input_ids)
        pooled = (vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, p=2, dim=-1)

    @torch.no_grad()
    def encode(self, texts: list[str], vocab: dict[str,int], batch_size: int = 64, device='cpu') -> np.ndarray:
        self.eval()
        outputs=[]
        for start in range(0, len(texts), batch_size):
            batch = pad_batch(texts[start:start+batch_size], vocab, device=device)
            outputs.append(self(batch).cpu().numpy())
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0, self.embedding.embedding_dim))

def mnr_loss(anchor_emb: torch.Tensor, positive_emb: torch.Tensor, temperature: float = 0.05):
    """Multiple Negatives Ranking / in-batch contrastive loss.

    Each anchor should match the positive in the same row; other positives in the
    batch act as in-batch negatives. Assumes normalized embeddings.
    """
    logits = (anchor_emb @ positive_emb.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels), logits

def cosine_similarity_loss(emb1: torch.Tensor, emb2: torch.Tensor, target: torch.Tensor):
    pred = F.cosine_similarity(emb1, emb2, dim=-1)
    return F.mse_loss(pred, target.float()), pred

def softmax_pair_features(a: torch.Tensor, b: torch.Tensor):
    return torch.cat([a, b, torch.abs(a-b)], dim=-1)

def evaluate_similarity(model: TinySentenceEncoder, vocab: dict[str,int], df: pd.DataFrame, device='cpu'):
    e1 = model.encode(df['sentence1'].tolist(), vocab, device=device)
    e2 = model.encode(df['sentence2'].tolist(), vocab, device=device)
    cosine = np.sum(e1*e2, axis=1)
    y = df['score'].to_numpy(dtype=float)
    return {
        'spearman_cosine': float(spearmanr(y, cosine).statistic),
        'pearson_cosine': float(pearsonr(y, cosine).statistic),
        'mean_positive_cosine': float(cosine[df['relation'].eq('paraphrase').to_numpy()].mean()),
        'mean_negative_cosine': float(cosine[df['relation'].eq('different_topic').to_numpy()].mean()),
    }, cosine

def train_toy_biencoder(pair_df: pd.DataFrame, sts_df: pd.DataFrame, epochs=90, batch_size=12, dim=64, lr=0.03, seed=42, device='cpu'):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # Use only positive NLI pairs for MNR training. Each pair is a hard positive;
    # in-batch positives become negatives for the other anchors.
    train = pair_df[pair_df['label'].eq(0)].reset_index(drop=True)
    texts = train['anchor'].tolist() + train['positive'].tolist() + sts_df['sentence1'].tolist() + sts_df['sentence2'].tolist()
    vocab = build_vocab(texts)
    model = TinySentenceEncoder(len(vocab), dim=dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history=[]
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train))
        losses=[]
        for start in range(0, len(order), batch_size):
            idx = order[start:start+batch_size]
            if len(idx) < 2:  # MNR needs at least 2 pairs to form in-batch negatives
                continue
            anchors = pad_batch(train.loc[idx,'anchor'].tolist(), vocab, device=device)
            positives = pad_batch(train.loc[idx,'positive'].tolist(), vocab, device=device)
            ea, ep = model(anchors), model(positives)
            loss, _ = mnr_loss(ea, ep, temperature=0.08)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.detach().cpu()))
        history.append({'epoch': epoch+1, 'loss': float(np.mean(losses)) if losses else float('nan')})
    return model, vocab, pd.DataFrame(history)

def retrieval_recall_at_1(model: TinySentenceEncoder, vocab: dict[str,int], pair_df: pd.DataFrame, device='cpu'):
    pos = pair_df[pair_df['label'].eq(0)].reset_index(drop=True)
    anchors = pos['anchor'].tolist()
    positives = pos['positive'].tolist()
    ea = model.encode(anchors, vocab, device=device)
    ep = model.encode(positives, vocab, device=device)
    scores = ea @ ep.T
    return float(np.mean(scores.argmax(axis=1) == np.arange(len(pos)))), scores
