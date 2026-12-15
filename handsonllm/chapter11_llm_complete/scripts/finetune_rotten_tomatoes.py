"""Fine-tune BERT on Rotten Tomatoes, following Chapter 11's supervised classification section.
Examples:
  python scripts/finetune_rotten_tomatoes.py --mode full --epochs 1
  python scripts/finetune_rotten_tomatoes.py --mode head-only --epochs 1
  python scripts/finetune_rotten_tomatoes.py --mode freeze-first --freeze-layers 10 --epochs 1
"""
import argparse, inspect, numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
from sklearn.metrics import f1_score, accuracy_score

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='bert-base-cased'); p.add_argument('--mode',choices=['full','head-only','freeze-first'],default='full'); p.add_argument('--freeze-layers',type=int,default=10); p.add_argument('--epochs',type=float,default=1); p.add_argument('--max-train',type=int,default=None); p.add_argument('--max-test',type=int,default=None); p.add_argument('--output-dir',default='outputs/bert-rotten-tomatoes')
    a=p.parse_args()
    ds=load_dataset('rotten_tomatoes')
    train=ds['train']; test=ds['test']
    if a.max_train: train=train.select(range(min(a.max_train,len(train))))
    if a.max_test: test=test.select(range(min(a.max_test,len(test))))
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2)
    if a.mode=='head-only':
        for name,param in model.named_parameters(): param.requires_grad=name.startswith('classifier')
    elif a.mode=='freeze-first':
        # Freeze embeddings and the first N encoder layers by stable module path.
        base=getattr(model, 'bert', None)
        if base is None: raise ValueError('This freeze-first helper expects a BERT sequence-classification model.')
        for param in base.embeddings.parameters(): param.requires_grad=False
        for layer in base.encoder.layer[:a.freeze_layers]:
            for param in layer.parameters(): param.requires_grad=False
    def tokenize(batch): return tokenizer(batch['text'],truncation=True)
    train_tok=train.map(tokenize,batched=True); test_tok=test.map(tokenize,batched=True)
    collator=DataCollatorWithPadding(tokenizer=tokenizer)
    def metrics(eval_pred):
        logits, labels=eval_pred; preds=np.argmax(logits,axis=-1)
        return {'f1':float(f1_score(labels,preds)),'accuracy':float(accuracy_score(labels,preds))}
    # eval_strategy replaced evaluation_strategy in transformers 4.46; pick whichever this install accepts.
    eval_key='eval_strategy' if 'eval_strategy' in inspect.signature(TrainingArguments).parameters else 'evaluation_strategy'
    args=TrainingArguments(output_dir=a.output_dir,learning_rate=2e-5,per_device_train_batch_size=16,per_device_eval_batch_size=16,num_train_epochs=a.epochs,weight_decay=.01,save_strategy='epoch',report_to='none',logging_strategy='epoch',**{eval_key:'epoch'})
    trainer_kwargs=dict(model=model,args=args,train_dataset=train_tok,eval_dataset=test_tok,data_collator=collator,compute_metrics=metrics)
    sig=inspect.signature(Trainer.__init__).parameters
    trainer_kwargs['processing_class' if 'processing_class' in sig else 'tokenizer']=tokenizer
    trainer=Trainer(**trainer_kwargs)
    print('Trainable parameters:',sum(x.numel() for x in model.parameters() if x.requires_grad))
    trainer.train(); print(trainer.evaluate()); trainer.save_model(a.output_dir); tokenizer.save_pretrained(a.output_dir)
if __name__=='__main__': main()
