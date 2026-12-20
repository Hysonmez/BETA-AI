"""STABIL CPU · timing GRU, then one confidence check at commitment."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from birlesik import Birlesik
from src.approval_eval import evaluate


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(os.environ.get(
        'CIKTI_DIZINI', ROOT/'run'/'approval')))
    args = parser.parse_args()
    print(evaluate(Path(os.environ.get('TEST_SETI', ROOT/'test-seti')), args.out, Birlesik()))
