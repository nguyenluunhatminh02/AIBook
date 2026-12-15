"""Fine-tune BERT for token-level NER on CoNLL-2003 with correct BIO subtoken alignment."""
import argparse, inspect, numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, TrainingArguments, Trainer
import evaluate
LABELS=['O','B-PER','I-PER','B-ORG','I-ORG','B-LOC','I-LOC','B-MISC','I-MISC']
LABEL2ID={x:i for i,x in enumerate(LABELS)}; ID2LABEL={i:x for i,x in enumerate(LABELS)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='bert-base-cased'); p.add_argument('--epochs',type=float,default=1); p.add_argument('--max-train',type=int,default=None); p.add_argument('--max-test',type=int,default=None); p.add_argument('--output-dir',default='outputs/bert-conll2003-ner'); a=p.parse_args()
    try:
        ds=load_dataset('conll2003',trust_remote_code=True)
    except Exception as exc:
        print('Could not load the original CoNLL-2003 loading script:', repr(exc))
        print('Trying the Parquet-compatible mirror lhoestq/conll2003 for recent datasets versions.')
        ds=load_dataset('lhoestq/conll2003')
    if a.max_train: ds['train']=ds['train'].select(range(min(a.max_train,len(ds['train']))))
    if a.max_test: ds['test']=ds['test'].select(range(min(a.max_test,len(ds['test']))))
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForTokenClassification.from_pretrained(a.model,num_labels=len(LABELS),id2label=ID2LABEL,label2id=LABEL2ID)
    def align(batch):
        enc=tokenizer(batch['tokens'],truncation=True,is_split_into_words=True)
        aligned=[]
        for i, word_labels in enumerate(batch['ner_tags']):
            word_ids=enc.word_ids(batch_index=i); out=[]; prev=None
            for wid in word_ids:
                if wid is None: out.append(-100)
                elif wid != prev: out.append(int(word_labels[wid]))
                else:
                    lab=int(word_labels[wid])
                    # CoNLL BIO IDs: odd IDs are B-*, next even ID is I-*
                    if lab in (1,3,5,7): lab += 1
                    out.append(lab)
                prev=wid
            aligned.append(out)
        enc['labels']=aligned
        return enc
    tokenized=ds.map(align,batched=True,remove_columns=ds['train'].column_names)
    collator=DataCollatorForTokenClassification(tokenizer=tokenizer)
    seqeval=evaluate.load('seqeval')
    def metrics(eval_pred):
        logits, labels=eval_pred; preds=np.argmax(logits,axis=2)
        true_preds=[]; true_labels=[]
        for pr, lab in zip(preds,labels):
            pseq=[]; lseq=[]
            for pi,li in zip(pr,lab):
                if li!=-100: pseq.append(ID2LABEL[int(pi)]); lseq.append(ID2LABEL[int(li)])
            true_preds.append(pseq); true_labels.append(lseq)
        result=seqeval.compute(predictions=true_preds,references=true_labels)
        return {'precision':result['overall_precision'],'recall':result['overall_recall'],'f1':result['overall_f1'],'accuracy':result['overall_accuracy']}
    args=TrainingArguments(output_dir=a.output_dir,learning_rate=2e-5,per_device_train_batch_size=16,per_device_eval_batch_size=16,num_train_epochs=a.epochs,weight_decay=.01,save_strategy='epoch',eval_strategy='epoch',report_to='none')
    kwargs=dict(model=model,args=args,train_dataset=tokenized['train'],eval_dataset=tokenized['test'],data_collator=collator,compute_metrics=metrics)
    sig=inspect.signature(Trainer.__init__).parameters; kwargs['processing_class' if 'processing_class' in sig else 'tokenizer']=tokenizer
    trainer=Trainer(**kwargs); trainer.train(); print(trainer.evaluate()); trainer.save_model(a.output_dir); tokenizer.save_pretrained(a.output_dir)
if __name__=='__main__': main()
