"""Optional contrastive fine-tuning of a text embedding model for retrieval.

Uses query-positive-document pairs and MultipleNegativesRankingLoss. Each other
positive document in a batch acts as an in-batch negative for a given query.
This is a teaching-sized template, not a benchmark training recipe.
"""
from pathlib import Path
import argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default='thenlper/gte-small')
    parser.add_argument('--epochs',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--output',default='outputs/fine_tuned_retriever')
    args=parser.parse_args()
    try:
        from sentence_transformers import SentenceTransformer, InputExample, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit('Install requirements-full.txt before running retriever fine-tuning.') from exc
    pairs=[
      ('why chunk long documents','Long documents are split into chunks because embedding models have context limits.'),
      ('how overlap preserves context','Overlapping chunks repeat surrounding words so adjacent passages retain context.'),
      ('what is dense retrieval','Dense retrieval embeds queries and documents and retrieves nearest vectors.'),
      ('how BM25 ranks documents','BM25 uses term frequency, inverse document frequency and document length.'),
      ('why use a reranker','A reranker scores query-document pairs and reorders a first-stage shortlist.'),
      ('what does MAP evaluate','Mean average precision averages average precision across retrieval queries.'),
      ('how RAG grounds generation','RAG retrieves evidence passages and provides them to a generator as context.'),
      ('what is multi-hop RAG','Multi-hop RAG performs sequential retrieval steps using intermediate facts.'),
    ]
    model=SentenceTransformer(args.model)
    train_examples=[InputExample(texts=[q,d]) for q,d in pairs]
    loader=DataLoader(train_examples,shuffle=True,batch_size=args.batch_size)
    loss=losses.MultipleNegativesRankingLoss(model)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    model.fit(train_objectives=[(loader,loss)],epochs=args.epochs,warmup_steps=max(1,len(loader)//10),output_path=str(out),show_progress_bar=True)
    print('Saved fine-tuned model to',out)
    print('This tiny synthetic dataset is only a code walkthrough; evaluate on held-out domain queries before use.')

if __name__=='__main__': main()
