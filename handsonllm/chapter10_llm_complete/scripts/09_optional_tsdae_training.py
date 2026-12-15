"""Optional TSDAE domain-adaptation starter.

Example:
  pip install -r requirements-models.txt
  python scripts/09_optional_tsdae_training.py --corpus data/domain_corpus.txt --epochs 1

Uses the sentence-transformers DenoisingAutoEncoderLoss API. API details can vary by
sentence-transformers version; see docs/MODEL_BACKED_TRAINING.md.
"""
from pathlib import Path
import argparse
from sentence_transformers import SentenceTransformer, losses, models
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from datasets import Dataset

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--corpus',default='data/domain_corpus.txt'); ap.add_argument('--model',default='bert-base-uncased'); ap.add_argument('--epochs',type=float,default=1); ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--output',default='outputs/tsdae-domain-adapted')
    a=ap.parse_args(); texts=[x.strip() for x in Path(a.corpus).read_text().splitlines() if x.strip()]
    dataset=Dataset.from_dict({'sentence':texts})
    word_model=models.Transformer(a.model)
    pooling=models.Pooling(word_model.get_word_embedding_dimension(),pooling_mode='cls')
    model=SentenceTransformer(modules=[word_model,pooling])
    loss=losses.DenoisingAutoEncoderLoss(model,decoder_name_or_path=a.model,tie_encoder_decoder=True)
    args=SentenceTransformerTrainingArguments(output_dir=a.output,num_train_epochs=a.epochs,per_device_train_batch_size=a.batch_size,fp16=False,report_to='none',save_strategy='epoch')
    trainer=SentenceTransformerTrainer(model=model,args=args,train_dataset=dataset,loss=loss)
    trainer.train(); model.save(a.output); print('Saved TSDAE model to',a.output)
if __name__=='__main__': main()
