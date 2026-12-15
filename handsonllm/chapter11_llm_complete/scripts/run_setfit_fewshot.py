"""Few-shot SetFit training on Rotten Tomatoes (requires internet + model download)."""
import argparse
from datasets import load_dataset
from setfit import SetFitModel, Trainer, TrainingArguments

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='sentence-transformers/all-mpnet-base-v2'); p.add_argument('--shots-per-class',type=int,default=16); p.add_argument('--max-test',type=int,default=None); p.add_argument('--output-dir',default='outputs/setfit-rotten-tomatoes'); a=p.parse_args()
    ds=load_dataset('rotten_tomatoes')
    # Balanced few-shot subset, sampled reproducibly per label.
    selected=[]
    for label in sorted(set(ds['train']['label'])):
        subset=ds['train'].filter(lambda x: x['label']==label).shuffle(seed=42).select(range(a.shots_per_class))
        selected.extend(subset.to_list())
    from datasets import Dataset
    train=Dataset.from_list(selected); test=ds['test']
    if a.max_test: test=test.select(range(min(a.max_test,len(test))))
    model=SetFitModel.from_pretrained(a.model)
    args=TrainingArguments(output_dir=a.output_dir,num_epochs=3,num_iterations=20,batch_size=16,report_to='none',seed=42)
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=test,metric='f1',column_mapping={'text':'text','label':'label'})
    trainer.train(); print(trainer.evaluate()); trainer.model.save_pretrained(a.output_dir)
if __name__=='__main__': main()
