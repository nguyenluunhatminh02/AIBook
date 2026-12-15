from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for name in ['01_embedding_models_and_contrastive_learning.py','02_nli_contrastive_examples.py','03_loss_functions.py','04_train_toy_biencoder.py','05_finetuning_and_augmented_sbert.py','06_tsdae_domain_adaptation.py','07_evaluate_embeddings.py']:
    print('\n'+'='*80+'\nRUN',name,flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],check=True,cwd=ROOT)
print('\nAll offline Chapter 10 labs completed.')
