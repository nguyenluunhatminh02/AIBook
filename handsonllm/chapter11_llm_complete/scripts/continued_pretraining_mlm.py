"""Continue BERT pretraining with MLM on Rotten Tomatoes review text (domain-adaptation demonstration)."""
import argparse, inspect
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, TrainingArguments, Trainer

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='bert-base-cased'); p.add_argument('--epochs',type=float,default=1); p.add_argument('--max-train',type=int,default=2000); p.add_argument('--max-eval',type=int,default=500); p.add_argument('--mlm-probability',type=float,default=.15); p.add_argument('--output-dir',default='outputs/bert-continued-mlm'); a=p.parse_args()
    ds=load_dataset('rotten_tomatoes'); train=ds['train'].select(range(min(a.max_train,len(ds['train'])))); val=ds['validation'].select(range(min(a.max_eval,len(ds['validation']))))
    tokenizer=AutoTokenizer.from_pretrained(a.model); model=AutoModelForMaskedLM.from_pretrained(a.model)
    def tok(batch): return tokenizer(batch['text'],truncation=True,max_length=128)
    train=train.map(tok,batched=True,remove_columns=train.column_names); val=val.map(tok,batched=True,remove_columns=val.column_names)
    collator=DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=True,mlm_probability=a.mlm_probability)
    args=TrainingArguments(output_dir=a.output_dir,learning_rate=2e-5,per_device_train_batch_size=16,per_device_eval_batch_size=16,num_train_epochs=a.epochs,weight_decay=.01,save_strategy='epoch',eval_strategy='epoch',report_to='none')
    kwargs=dict(model=model,args=args,train_dataset=train,eval_dataset=val,data_collator=collator)
    sig=inspect.signature(Trainer.__init__).parameters; kwargs['processing_class' if 'processing_class' in sig else 'tokenizer']=tokenizer
    trainer=Trainer(**kwargs); trainer.train(); print(trainer.evaluate()); trainer.save_model(a.output_dir); tokenizer.save_pretrained(a.output_dir)
if __name__=='__main__': main()
