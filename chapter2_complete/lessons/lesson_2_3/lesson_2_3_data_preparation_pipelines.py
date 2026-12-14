from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from run_chapter2 import lesson_2_3
if __name__=="__main__": lesson_2_3(use_real="--real" in sys.argv)
