"""Convenience entrypoint. Examples are in README."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCRIPTS={"offline":"run_all_offline.py","roberta":"run_roberta_classifier.py","embedding":"run_embedding_classifier.py","zero-shot":"run_embedding_zero_shot.py","flan-t5":"run_flan_t5.py","openai":"run_openai_responses.py"}
def main():
 p=argparse.ArgumentParser(); p.add_argument("method",choices=SCRIPTS); p.add_argument("args",nargs=argparse.REMAINDER); a=p.parse_args()
 script=ROOT/"scripts"/SCRIPTS[a.method]
 subprocess.run([sys.executable,str(script),*a.args],cwd=ROOT,check=True)
if __name__=="__main__":main()
