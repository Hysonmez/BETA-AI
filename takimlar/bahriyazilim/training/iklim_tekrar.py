"""O1-11 web terminalinden 1 Hz alınan değerleri kaynak CRC ile denetle."""
from pathlib import Path
import json
import sys
import zlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ida import Climate,archive
from ida_sina import compare


def board():
    raw=(ROOT/'docs/v7/o1-ham.txt').read_text().split()
    samples=[tuple(map(int,r.split('/'))) for r in raw]
    if len(samples)!=120 or zlib.crc32(str(samples).encode())!=1505530594:
        raise ValueError('O1 ölçümleri eksik veya değişmiş')
    return [((t-15887.515151)*2.517700195/1000,h*1.525878906/1000) for t,h in samples]


def score(samples):
    m=Climate()
    rows=[m.add(x,'archive') for x in samples]
    return dict(count=len(samples), temp_range=[min(x[0] for x in samples),max(x[0] for x in samples)],
                rh_range=[min(x[1] for x in samples),max(x[1] for x in samples)],
                forecast30=compare(rows))


if __name__=='__main__':
    print(json.dumps({'o1-11':score(board()),'archive':score(archive())},indent=2))
