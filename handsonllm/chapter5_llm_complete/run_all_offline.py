"""Run all Chapter 5 offline labs. No model downloads or API calls."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parent
scripts=['01_arxiv_data_and_eda.py','02_text_clustering_pipeline.py','03_inspect_clusters.py','04_ctfidf_topic_modeling.py','06_topic_representation_blocks.py','07_chapter5_review.py']
for name in scripts:
    print(f'\n===== {name} =====',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],check=True,cwd=ROOT)
print('\nAll offline labs completed.')
