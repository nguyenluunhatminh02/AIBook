"""Optional model-backed training using sentence-transformers.

Downloads pretrained weights and GLUE data. Use a GPU for meaningful training.
Example:
  pip install -r requirements-models.txt
  python scripts/08_optional_sentence_transformer_training.py --max-train 5000 --epochs 1

This is a compact adaptation of the book's MNLI -> entailment pairs -> MNR training path.
"""
from pathlib import Path
import argparse
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator

ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--max-train',type=int,default=5000); ap.add_argument('--epochs',type=float,default=1); ap.add_argument('--batch-size',type=int,default=16); ap.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2'); ap.add_argument('--output',default=str(ROOT/'outputs/finetuned_minilm_mnr'))
    args=ap.parse_args()
    # Book's MNLI mapping: 0=entailment, 1=neutral, 2=contradiction.
    ds=load_dataset('glue','mnli',split='train').select(range(args.max_train))
    ds=ds.filter(lambda x: x['label']==0)
    ds=ds.select_columns(['premise','hypothesis']).rename_columns({'premise':'anchor','hypothesis':'positive'})
    if len(ds)<2: raise RuntimeError('Need at least two entailment pairs for in-batch negatives.')
    model=SentenceTransformer(args.model)
    loss=losses.MultipleNegativesRankingLoss(model)
    train_args=SentenceTransformerTrainingArguments(
        output_dir=args.output, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=2e-5, warmup_ratio=0.1, fp16=torch.cuda.is_available(),
        logging_steps=25, save_strategy='epoch', report_to='none'
    )
    trainer=SentenceTransformerTrainer(model=model,args=train_args,train_dataset=ds,loss=loss)
    trainer.train(); model.save(args.output)
    # Optional STS-B evaluator on the validation split.
    try:
        sts=load_dataset('glue','stsb',split='validation')
        evaluator=EmbeddingSimilarityEvaluator(sts['sentence1'],sts['sentence2'],[float(x)/5 for x in sts['label']],name='stsb-dev')
        print('STSB:',evaluator(model))
    except Exception as e:
        print('Training finished; STSB evaluation skipped:',repr(e))
    print('Saved:',args.output,'| train pairs:',len(ds))
if __name__=='__main__': main()
