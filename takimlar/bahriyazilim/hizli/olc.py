"""Optional STABIL CPU entry point. Input and output match src.evaluate10."""
from pathlib import Path
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluate10 import evaluate
from gru_tam import Candidate

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=Path(os.environ.get('CIKTI_DIZINI',ROOT/'run'/'hizli')))
    args=cli.parse_args()
    model=Candidate()
    print(evaluate(Path(os.environ.get('TEST_SETI',ROOT/'test-seti')),args.out,model=model))
