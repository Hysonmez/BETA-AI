"""Convenience entry for the paced schedule."""
import argparse
from pathlib import Path
from .duration18 import run


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out, paced=True)
